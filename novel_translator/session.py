"""会话状态：用于断点续译。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .chunker import Chunk
from .utils import get_logger, safe_filename

logger = get_logger()


@dataclass
class TranslatedPair:
    """一对已翻译完成的原文/译文。"""

    index: int
    source: str
    target: str
    chapter_title: str | None = None
    char_start: int = 0
    char_end: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass
class SessionState:
    """整次翻译任务的可序列化状态。"""

    session_id: str
    source_path: str
    source_sha1: str
    total_chunks: int
    next_chunk_index: int = 0
    summary: str = ""
    glossary: dict[str, dict] = field(default_factory=dict)
    completed: list[TranslatedPair] = field(default_factory=list)
    config_snapshot: dict = field(default_factory=dict)


class SessionStore:
    """会话状态在磁盘上的存储管理器。"""

    def __init__(self, base_dir: str | Path, session_id: str) -> None:
        self.base_dir = Path(base_dir)
        self.session_id = safe_filename(session_id)
        self.dir = self.base_dir / self.session_id
        self.dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 路径
    # ------------------------------------------------------------------

    @property
    def state_path(self) -> Path:
        """会话主状态文件。"""
        return self.dir / "state.json"

    @property
    def glossary_path(self) -> Path:
        """术语表文件（同时也写到这里方便人工编辑）。"""
        return self.dir / "glossary.json"

    @property
    def summary_path(self) -> Path:
        """剧情备忘录文本。"""
        return self.dir / "summary.txt"

    @property
    def trace_jsonl(self) -> Path:
        """每个 chunk 的详细 trace（追加写）。"""
        return self.dir / "trace.jsonl"

    # ------------------------------------------------------------------
    # 序列化
    # ------------------------------------------------------------------

    def save(self, state: SessionState) -> None:
        """把当前状态原子地刷盘。"""
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(_asdict_state(state), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(self.state_path)

        # 同步写一份独立 glossary / summary 方便审校
        self.glossary_path.write_text(
            json.dumps(state.glossary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.summary_path.write_text(state.summary, encoding="utf-8")

    def load(self) -> SessionState | None:
        """加载状态；文件不存在或不可解析时返回 None。"""
        if not self.state_path.exists():
            return None
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logger.warning("会话状态 %s 损坏，重新开始。", self.state_path)
            return None
        return _state_from_dict(data)

    def exists(self) -> bool:
        """状态文件是否已经存在。"""
        return self.state_path.exists()


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def _asdict_state(state: SessionState) -> dict:
    d = asdict(state)
    return d


def _state_from_dict(d: dict) -> SessionState:
    completed_raw = d.get("completed") or []
    completed = [TranslatedPair(**c) for c in completed_raw]
    return SessionState(
        session_id=d["session_id"],
        source_path=d["source_path"],
        source_sha1=d["source_sha1"],
        total_chunks=d["total_chunks"],
        next_chunk_index=d.get("next_chunk_index", 0),
        summary=d.get("summary", ""),
        glossary=d.get("glossary", {}),
        completed=completed,
        config_snapshot=d.get("config_snapshot", {}),
    )


def chunks_signature(chunks: list[Chunk]) -> dict:
    """生成 chunks 的小指纹，用于检测断点续译时切分是否一致。"""
    return {
        "count": len(chunks),
        "total_tokens": sum(c.token_count for c in chunks),
        "total_chars": sum(c.char_count for c in chunks),
    }
