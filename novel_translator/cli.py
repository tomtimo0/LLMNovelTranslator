"""CLI 入口（click）。

子命令：
- translate  : 翻译整本小说
- resume     : 从上次断点续译
- styles     : 列出可用文风卡
- glossary   : 查看 / 导入 / 导出术语表
- chunks     : 仅做分块（不翻译），用于检查切分质量
"""

from __future__ import annotations

import json
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from . import __version__
from .chunker import make_chunks
from .config import load_config
from .glossary import Glossary
from .session import SessionStore
from .style_cards import STYLE_CARDS, list_style_cards
from .translator import NovelTranslator
from .utils import read_text, safe_filename, setup_logger

console = Console()


def _build_app(config: str | None):
    """加载配置 + 初始化 logger。"""
    cfg = load_config(config_path=config)
    setup_logger()
    return cfg


# ---------------------------------------------------------------------------
# root
# ---------------------------------------------------------------------------


@click.group(help="基于 DeepSeek 的小说翻译智能体。")
@click.version_option(__version__, prog_name="novel-translator")
def cli() -> None:
    """CLI 主入口。"""
    pass


# ---------------------------------------------------------------------------
# translate
# ---------------------------------------------------------------------------


@cli.command(help="翻译整本小说。")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--config", "-c", type=click.Path(exists=True, dir_okay=False), default=None,
              help="自定义 YAML 配置文件路径。")
@click.option("--session-id", default=None, help="会话 ID（用于断点续译；默认取源文件名）。")
@click.option("--style", default=None, help="覆盖配置中的文风卡。")
@click.option("--model", default=None, help="覆盖配置中的模型名（如 deepseek-chat）。")
@click.option("--no-stream", is_flag=True, default=False, help="关闭流式输出（出错排查时常用）。")
@click.option("--no-glossary", is_flag=True, default=False, help="本次不自动抽取术语。")
@click.option("--max-context", type=int, default=None,
              help="覆盖模型上下文总上限 tokens（如 1000000）。")
@click.option("--max-output", type=int, default=None,
              help="覆盖单次响应输出 tokens（如 16000、384000）。")
def translate(
    source: Path,
    config: str | None,
    session_id: str | None,
    style: str | None,
    model: str | None,
    no_stream: bool,
    no_glossary: bool,
    max_context: int | None,
    max_output: int | None,
) -> None:
    """翻译子命令实现。"""
    cfg = _build_app(config)
    if style:
        cfg.translation.style_card = style
    if model:
        cfg.llm.model = model
    if no_stream:
        cfg.llm.stream = False
    if no_glossary:
        cfg.translation.extract_glossary = False
    if max_context:
        cfg.llm.max_context_tokens = max_context
    if max_output:
        cfg.llm.max_output_tokens = max_output

    translator = NovelTranslator(cfg)
    translator.translate_file(source, session_id=session_id, resume=False)


# ---------------------------------------------------------------------------
# resume
# ---------------------------------------------------------------------------


@cli.command(help="从上次断点继续翻译。")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--config", "-c", type=click.Path(exists=True, dir_okay=False), default=None)
@click.option("--session-id", default=None, help="会话 ID；默认取源文件名。")
@click.option("--style", default=None)
@click.option("--model", default=None)
@click.option("--no-stream", is_flag=True, default=False)
@click.option("--no-glossary", is_flag=True, default=False)
@click.option("--max-context", type=int, default=None)
@click.option("--max-output", type=int, default=None)
def resume(
    source: Path,
    config: str | None,
    session_id: str | None,
    style: str | None,
    model: str | None,
    no_stream: bool,
    no_glossary: bool,
    max_context: int | None,
    max_output: int | None,
) -> None:
    """断点续译子命令实现。"""
    cfg = _build_app(config)
    if style:
        cfg.translation.style_card = style
    if model:
        cfg.llm.model = model
    if no_stream:
        cfg.llm.stream = False
    if no_glossary:
        cfg.translation.extract_glossary = False
    if max_context:
        cfg.llm.max_context_tokens = max_context
    if max_output:
        cfg.llm.max_output_tokens = max_output

    translator = NovelTranslator(cfg)
    translator.translate_file(source, session_id=session_id, resume=True)


# ---------------------------------------------------------------------------
# styles
# ---------------------------------------------------------------------------


@cli.command(help="列出可用的文风卡。")
def styles() -> None:
    """打印所有文风卡及其简述。"""
    table = Table(title="可用文风卡", show_lines=True)
    table.add_column("名称", style="bold cyan")
    table.add_column("摘要")
    for name in list_style_cards():
        first_lines = [
            line.strip("- ").strip()
            for line in STYLE_CARDS[name].splitlines()
            if line.startswith("- ")
        ][:2]
        table.add_row(name, "\n".join(first_lines))
    console.print(table)


# ---------------------------------------------------------------------------
# chunks
# ---------------------------------------------------------------------------


@cli.command(help="只对源文件做切分，不调用 LLM（用来检查分块是否合理）。")
@click.argument("source", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--config", "-c", type=click.Path(exists=True, dir_okay=False), default=None)
@click.option("--show", type=int, default=5, help="展示前 N 块的预览。")
def chunks(source: Path, config: str | None, show: int) -> None:
    """分块预检子命令。"""
    cfg = _build_app(config)
    text = read_text(source)
    cs = make_chunks(
        text,
        target_tokens=cfg.translation.chunk_target_tokens,
        max_tokens=cfg.translation.chunk_max_tokens,
        min_tail_tokens=cfg.translation.chunk_min_tail_tokens,
    )
    console.print(
        f"总分块: [bold]{len(cs)}[/]    "
        f"总字符: {sum(c.char_count for c in cs)}    "
        f"总 token 估算: {sum(c.token_count for c in cs)}"
    )
    table = Table(title="前若干块预览", show_lines=False)
    table.add_column("#", justify="right")
    table.add_column("章节")
    table.add_column("字符", justify="right")
    table.add_column("tokens", justify="right")
    table.add_column("开头预览")
    for c in cs[:show]:
        preview = c.text.replace("\n", " ")[:60]
        table.add_row(
            str(c.index + 1),
            c.chapter_title or "-",
            str(c.char_count),
            str(c.token_count),
            preview,
        )
    console.print(table)


# ---------------------------------------------------------------------------
# glossary
# ---------------------------------------------------------------------------


@cli.group(help="查看 / 导入 / 导出术语表。")
def glossary() -> None:
    """术语表子命令组。"""
    pass


@glossary.command("show", help="查看某次会话的术语表。")
@click.argument("session_id")
@click.option("--config", "-c", type=click.Path(exists=True, dir_okay=False), default=None)
def glossary_show(session_id: str, config: str | None) -> None:
    """打印术语表。"""
    cfg = _build_app(config)
    store = SessionStore(cfg.session.base_dir, session_id)
    g = Glossary.load(store.glossary_path)
    if not len(g):
        console.print("[yellow]术语表为空。[/]")
        return
    table = Table(title=f"术语表  ({len(g)} 条)", show_lines=False)
    table.add_column("原文", style="cyan")
    table.add_column("译文", style="green")
    table.add_column("类别")
    table.add_column("备注")
    for src, entry in sorted(g.to_dict().items(), key=lambda kv: kv[1].get("category", "")):
        table.add_row(
            src,
            entry.get("target", ""),
            entry.get("category", ""),
            entry.get("note", ""),
        )
    console.print(table)


@glossary.command("import", help="把外部术语表 JSON 合并到一个会话中。")
@click.argument("session_id")
@click.argument("json_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--config", "-c", type=click.Path(exists=True, dir_okay=False), default=None)
def glossary_import(session_id: str, json_path: Path, config: str | None) -> None:
    """从 JSON 文件合并术语条目到指定会话。"""
    cfg = _build_app(config)
    store = SessionStore(cfg.session.base_dir, session_id)
    g = Glossary.load(store.glossary_path)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "entries" in data:
        entries = data["entries"]
    elif isinstance(data, list):
        entries = data
    elif isinstance(data, dict):
        entries = [{"source": k, **v} for k, v in data.items() if isinstance(v, dict)]
    else:
        raise click.ClickException("无法识别的术语 JSON 结构。")
    added, updated = g.merge_entries(entries)
    g.save(store.glossary_path)
    console.print(
        f"[green]已合并[/]: +{added} 新增, ~{updated} 更新, 共 {len(g)} 条。"
    )


@glossary.command("export", help="导出会话的术语表到外部文件。")
@click.argument("session_id")
@click.argument("out_path", type=click.Path(dir_okay=False, path_type=Path))
@click.option("--config", "-c", type=click.Path(exists=True, dir_okay=False), default=None)
def glossary_export(session_id: str, out_path: Path, config: str | None) -> None:
    """导出术语表。"""
    cfg = _build_app(config)
    store = SessionStore(cfg.session.base_dir, session_id)
    g = Glossary.load(store.glossary_path)
    g.save(out_path)
    console.print(f"[green]已导出[/] {len(g)} 条到 {out_path}")


# ---------------------------------------------------------------------------
# sessions
# ---------------------------------------------------------------------------


@cli.command("sessions", help="列出所有已有会话。")
@click.option("--config", "-c", type=click.Path(exists=True, dir_okay=False), default=None)
def list_sessions(config: str | None) -> None:
    """列出 sessions/ 下所有会话的进度。"""
    cfg = _build_app(config)
    base = Path(cfg.session.base_dir)
    if not base.exists():
        console.print("[yellow]尚无任何会话。[/]")
        return
    table = Table(title="已有会话", show_lines=False)
    table.add_column("session_id", style="cyan")
    table.add_column("进度", justify="right")
    table.add_column("术语", justify="right")
    table.add_column("源文件")
    for sub in sorted(base.iterdir()):
        if not sub.is_dir():
            continue
        store = SessionStore(base, sub.name)
        st = store.load()
        if st is None:
            continue
        table.add_row(
            sub.name,
            f"{st.next_chunk_index}/{st.total_chunks}",
            str(len(st.glossary)),
            st.source_path,
        )
    console.print(table)


if __name__ == "__main__":  # pragma: no cover
    cli()
