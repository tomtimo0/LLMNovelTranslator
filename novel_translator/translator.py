"""翻译主智能体：分块 → 注入上下文 → 调 LLM → 更新术语/摘要 → 持久化。"""

from __future__ import annotations

import hashlib
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.text import Text

from .chunker import Chunk, make_chunks
from .config import AppConfig
from .glossary import Glossary, extract_glossary_via_llm
from .llm import LLMClient, estimate_messages_tokens, estimate_tokens
from .prompts import build_translation_messages
from .session import SessionState, SessionStore, TranslatedPair, chunks_signature
from .summarizer import summarize_history
from .utils import (
    append_jsonl,
    ensure_dir,
    get_logger,
    read_text,
    safe_filename,
    truncate_for_log,
    write_text,
)

logger = get_logger()
console = Console()


# ---------------------------------------------------------------------------
# 进度回调
# ---------------------------------------------------------------------------


class _StreamPanel:
    """流式输出展示的小工具：把模型实时吐出的字符渲染到 rich Panel 中。"""

    def __init__(self, title: str, *, max_lines: int = 14) -> None:
        self.title = title
        self.max_lines = max_lines
        self._buf: list[str] = []
        self._live: Live | None = None

    def __enter__(self) -> "_StreamPanel":
        self._live = Live(self._render(), console=console, refresh_per_second=12, transient=True)
        self._live.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._live:
            self._live.__exit__(exc_type, exc, tb)
            self._live = None

    def feed(self, piece: str) -> None:
        self._buf.append(piece)
        if self._live:
            self._live.update(self._render())

    def _render(self):
        text = "".join(self._buf)
        lines = text.splitlines() or [""]
        if len(lines) > self.max_lines:
            lines = ["…"] + lines[-self.max_lines + 1 :]
        body = Text("\n".join(lines), style="white")
        return Panel(body, title=self.title, border_style="cyan")


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------


class NovelTranslator:
    """小说翻译智能体的主编排器。"""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.client = LLMClient(cfg.llm)

    # ------------------------------------------------------------------
    # 公共入口
    # ------------------------------------------------------------------

    def translate_file(
        self,
        source_path: str | Path,
        *,
        session_id: str | None = None,
        resume: bool = False,
    ) -> Path:
        """翻译整本小说。

        @param {string|Path} source_path - 输入文本文件路径。
        @param {string|null} session_id - 会话 ID；默认取源文件名。
        @param {boolean} resume - 是否尝试从已有会话续译。
        @returns {Path} 输出译文文件路径。
        """
        source_path = Path(source_path).resolve()
        if not source_path.exists():
            raise FileNotFoundError(source_path)

        raw_text = read_text(source_path)
        sha1 = hashlib.sha1(raw_text.encode("utf-8")).hexdigest()
        session_id = session_id or source_path.stem
        store = SessionStore(self.cfg.session.base_dir, session_id)

        chunks = make_chunks(
            raw_text,
            target_tokens=self.cfg.translation.chunk_target_tokens,
            max_tokens=self.cfg.translation.chunk_max_tokens,
            min_tail_tokens=self.cfg.translation.chunk_min_tail_tokens,
        )
        sig = chunks_signature(chunks)
        console.print(
            f"[bold cyan]源文件[/]: {source_path.name}  "
            f"字符={sig['total_chars']}  估算 tokens={sig['total_tokens']}  "
            f"分块={sig['count']}"
        )

        state = self._init_state(
            store=store,
            source_path=source_path,
            sha1=sha1,
            chunks=chunks,
            resume=resume,
        )

        out_dir = ensure_dir(Path(self.cfg.output.base_dir) / safe_filename(session_id))
        out_path = out_dir / f"{safe_filename(session_id)}.zh.txt"
        bilingual_path = out_dir / f"{safe_filename(session_id)}.bilingual.txt"

        glossary = Glossary(state.glossary)

        for idx in range(state.next_chunk_index, len(chunks)):
            chunk = chunks[idx]
            t0 = time.time()
            console.rule(
                f"[bold]分块 {idx + 1}/{len(chunks)}[/] "
                f"({chunk.token_count} src-tokens"
                + (f", 章节《{chunk.chapter_title}》" if chunk.chapter_title else "")
                + ")"
            )

            translation = self._translate_chunk(
                chunk=chunk,
                summary=state.summary,
                recent_pairs=self._recent_pairs(state),
                glossary=glossary,
            )

            pair = TranslatedPair(
                index=chunk.index,
                source=chunk.text,
                target=translation,
                chapter_title=chunk.chapter_title,
                char_start=chunk.char_start,
                char_end=chunk.char_end,
            )
            state.completed.append(pair)
            state.next_chunk_index = idx + 1

            # 写出译文（追加 + 全量重写两种方案中选追加，但每次都同步重写出双语版避免漂移）
            self._append_output(out_path, translation)
            if self.cfg.output.save_bilingual:
                self._append_bilingual(bilingual_path, chunk, translation)
            if self.cfg.output.save_jsonl_trace:
                append_jsonl(
                    store.trace_jsonl,
                    {
                        "index": chunk.index,
                        "chapter_title": chunk.chapter_title,
                        "char_start": chunk.char_start,
                        "char_end": chunk.char_end,
                        "src_tokens": chunk.token_count,
                        "elapsed_s": round(time.time() - t0, 2),
                        "source_preview": truncate_for_log(chunk.text, 120),
                        "target_preview": truncate_for_log(translation, 120),
                    },
                )

            # 术语抽取
            if self.cfg.translation.extract_glossary:
                try:
                    new_entries = extract_glossary_via_llm(
                        self.client,
                        source=chunk.text,
                        target=translation,
                        glossary=glossary,
                    )
                    added, updated = glossary.merge_entries(new_entries)
                    if added or updated:
                        console.print(
                            f"  [green]术语表[/]: +{added} 新增, ~{updated} 更新, "
                            f"共 {len(glossary)} 条"
                        )
                except Exception as e:  # pragma: no cover
                    logger.warning("术语抽取失败：%s", e)

            state.glossary = glossary.to_dict()

            # 摘要刷新（按阈值或按周期）
            self._maybe_refresh_summary(state, force_idx=idx)

            # 落盘
            if self.cfg.session.save_every_chunk:
                store.save(state)

            elapsed = time.time() - t0
            console.print(
                f"  [dim]耗时 {elapsed:.1f}s  译文 {len(translation)} 字  "
                f"累计 {idx + 1}/{len(chunks)}[/]"
            )

        store.save(state)
        console.print(f"\n[bold green]完成![/] 译文已保存到: {out_path}")
        return out_path

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    def _init_state(
        self,
        *,
        store: SessionStore,
        source_path: Path,
        sha1: str,
        chunks: list[Chunk],
        resume: bool,
    ) -> SessionState:
        """初始化或恢复会话状态。"""
        sig = chunks_signature(chunks)
        existing = store.load() if resume else None
        if existing:
            if existing.source_sha1 != sha1:
                console.print(
                    "[yellow]警告：源文件 sha1 与已有会话不一致，"
                    "可能源文本被修改过；将以已有进度为准继续。[/]"
                )
            if existing.total_chunks != sig["count"]:
                console.print(
                    "[yellow]警告：分块数发生变化（旧 "
                    f"{existing.total_chunks} → 新 {sig['count']}），可能影响续译位置。[/]"
                )
            console.print(
                f"[bold yellow]续译[/] 从第 {existing.next_chunk_index + 1} "
                f"块开始（共 {sig['count']} 块）。术语表 {len(existing.glossary)} 条。"
            )
            return existing

        state = SessionState(
            session_id=store.session_id,
            source_path=str(source_path),
            source_sha1=sha1,
            total_chunks=sig["count"],
            next_chunk_index=0,
            config_snapshot={
                "llm": asdict(self.cfg.llm) | {"api_key": "***"},
                "translation": asdict(self.cfg.translation),
            },
        )
        store.save(state)
        # 新任务，清空旧输出
        out_dir = ensure_dir(Path(self.cfg.output.base_dir) / store.session_id)
        for fname in (
            f"{store.session_id}.zh.txt",
            f"{store.session_id}.bilingual.txt",
        ):
            p = out_dir / fname
            if p.exists():
                p.unlink()
        return state

    def _recent_pairs(self, state: SessionState) -> list[tuple[str, str]]:
        """取最近若干 (源, 译) 对作为风格延续上下文。"""
        n = max(0, self.cfg.translation.recent_window_pairs)
        if n == 0 or not state.completed:
            return []
        return [(p.source, p.target) for p in state.completed[-n:]]

    def _translate_chunk(
        self,
        *,
        chunk: Chunk,
        summary: str,
        recent_pairs: list[tuple[str, str]],
        glossary: Glossary,
    ) -> str:
        """翻译单个 chunk（含动态预算控制 + 流式展示）。"""
        recent_pairs = self._fit_context_budget(
            chunk_text=chunk.text,
            summary=summary,
            recent_pairs=recent_pairs,
            glossary=glossary,
            chapter_title=chunk.chapter_title,
        )
        messages = build_translation_messages(
            source_text=chunk.text,
            source_language=self.cfg.translation.source_language,
            target_language=self.cfg.translation.target_language,
            style_card_name=self.cfg.translation.style_card,
            glossary=glossary.to_dict(),
            summary=summary,
            recent_pairs=recent_pairs,
            chapter_title=chunk.chapter_title,
        )

        prompt_tokens = estimate_messages_tokens(messages)
        max_out = max(
            512,
            min(
                self.cfg.llm.max_output_tokens,
                self.cfg.llm.max_context_tokens - prompt_tokens - 256,
            ),
        )
        logger.info(
            "调用翻译：prompt≈%dtok，预留输出≤%dtok",
            prompt_tokens,
            max_out,
        )

        if self.cfg.llm.stream:
            with _StreamPanel(title=f"chunk #{chunk.index + 1} 流式译文") as panel:
                resp = self.client.chat(
                    messages,
                    max_tokens=max_out,
                    on_delta=panel.feed,
                )
        else:
            resp = self.client.chat(messages, max_tokens=max_out, stream=False)

        if resp.truncated:
            logger.warning(
                "chunk #%d 输出被截断（finish_reason=length）；考虑调小 chunk_target_tokens。",
                chunk.index,
            )
        return resp.content.strip()

    def _fit_context_budget(
        self,
        *,
        chunk_text: str,
        summary: str,
        recent_pairs: list[tuple[str, str]],
        glossary: Glossary,
        chapter_title: str | None,
    ) -> list[tuple[str, str]]:
        """当上下文太长时，逐步丢弃最老的 recent_pair 直到能放下。"""
        max_ctx = self.cfg.llm.max_context_tokens
        reserve_out = self.cfg.llm.max_output_tokens
        budget = int(max_ctx * 0.95) - reserve_out

        pairs = list(recent_pairs)
        while True:
            msgs = build_translation_messages(
                source_text=chunk_text,
                source_language=self.cfg.translation.source_language,
                target_language=self.cfg.translation.target_language,
                style_card_name=self.cfg.translation.style_card,
                glossary=glossary.to_dict(),
                summary=summary,
                recent_pairs=pairs,
                chapter_title=chapter_title,
            )
            est = estimate_messages_tokens(msgs)
            if est <= budget or not pairs:
                return pairs
            logger.info("上下文超预算 (%d>%d)，丢弃最老的一对近文。", est, budget)
            pairs = pairs[1:]

    def _maybe_refresh_summary(self, state: SessionState, *, force_idx: int) -> None:
        """根据阈值或周期决定是否刷新摘要，并把被折叠的对从 state.completed 中"压平"。

        策略：
        - 计算当前提示 token 预估占用（用最近一次配置）。
        - 若 (估算上下文 / 上限) > threshold，或 (force_idx+1) % refresh_every == 0：
            * 把 state.completed 中除最后 recent_window_pairs 对以外的内容，
              一起喂给 summarizer，得到新摘要；
            * 已被折叠的 pair 从内存中清掉（释放 token 预算），
              但译文已经在输出文件里、JSONL trace 里、磁盘 state 历史里都保留了。
        """
        n_keep = max(self.cfg.translation.recent_window_pairs, 1)
        if len(state.completed) <= n_keep:
            return

        ctx_estimate = self._estimate_current_prompt_tokens(state)
        ratio = ctx_estimate / max(1, self.cfg.llm.max_context_tokens)
        periodic = (
            self.cfg.translation.refresh_summary_every_n_chunks > 0
            and (force_idx + 1) % self.cfg.translation.refresh_summary_every_n_chunks == 0
        )

        if ratio < self.cfg.translation.compression_threshold and not periodic:
            return

        to_fold = state.completed[:-n_keep]
        if not to_fold:
            return
        console.print(
            f"  [magenta]上下文压缩[/]: 预估占用比={ratio:.2%}，"
            f"折叠 {len(to_fold)} 对历史到摘要 …"
        )
        pairs = [(p.source, p.target) for p in to_fold]
        new_summary = summarize_history(
            self.client,
            prev_summary=state.summary,
            pairs=pairs,
        )
        state.summary = new_summary
        # 只保留最后 n_keep 对，作为风格延续窗口
        state.completed = state.completed[-n_keep:]

    def _estimate_current_prompt_tokens(self, state: SessionState) -> int:
        """估算下一次调用大致需要的提示 token 数。"""
        recent_pairs = [
            (p.source, p.target)
            for p in state.completed[-self.cfg.translation.recent_window_pairs :]
        ]
        # 用一个空 chunk 占位评估固定开销
        msgs = build_translation_messages(
            source_text="",
            source_language=self.cfg.translation.source_language,
            target_language=self.cfg.translation.target_language,
            style_card_name=self.cfg.translation.style_card,
            glossary=state.glossary,
            summary=state.summary,
            recent_pairs=recent_pairs,
            chapter_title=None,
        )
        base = estimate_messages_tokens(msgs)
        # 加上单 chunk 平均预算
        return base + self.cfg.translation.chunk_target_tokens

    # ------------------------------------------------------------------
    # 输出
    # ------------------------------------------------------------------

    @staticmethod
    def _append_output(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(text.rstrip() + "\n\n")

    @staticmethod
    def _append_bilingual(path: Path, chunk: Chunk, target: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(f"========== 分块 #{chunk.index + 1}")
            if chunk.chapter_title:
                f.write(f"  《{chunk.chapter_title}》")
            f.write(" ==========\n\n")
            f.write("【原文】\n")
            f.write(chunk.text.rstrip() + "\n\n")
            f.write("【译文】\n")
            f.write(target.rstrip() + "\n\n")
