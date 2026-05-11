"""文本分块器：按章节 / 自然段 / 对白边界智能切分。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .llm import estimate_tokens


# ---------------------------------------------------------------------------
# 章节分割
# ---------------------------------------------------------------------------

CHAPTER_PATTERNS = [
    # 中文章节
    re.compile(r"^\s*第[\d零一二三四五六七八九十百千]+[章回卷节话]\s*[^\n]*$", re.MULTILINE),
    # 数字带分隔
    re.compile(r"^\s*Chapter\s+\d+\b[^\n]*$", re.MULTILINE | re.IGNORECASE),
    # 日语
    re.compile(r"^\s*第[\d〇一二三四五六七八九十百千]+[章話幕巻節]\s*[^\n]*$", re.MULTILINE),
    re.compile(r"^\s*プロローグ\s*[^\n]*$|^\s*エピローグ\s*[^\n]*$", re.MULTILINE),
]


@dataclass
class Chunk:
    """一个分块单元。"""

    index: int
    text: str
    char_count: int
    token_count: int
    chapter_title: str | None = None
    # 该分块在整本书中的字符偏移（起始/结束，左闭右开），便于断点核对
    char_start: int = 0
    char_end: int = 0
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 分块主流程
# ---------------------------------------------------------------------------


def split_chapters(text: str) -> list[tuple[str | None, str]]:
    """把整本小说切成若干 (章节标题, 章节正文) 段。

    若文中无任何可识别的章节标题，则返回 `[(None, text)]`。
    """
    # 合并所有匹配位置
    matches: list[tuple[int, str]] = []
    for pat in CHAPTER_PATTERNS:
        for m in pat.finditer(text):
            matches.append((m.start(), m.group().strip()))
    matches.sort(key=lambda x: x[0])

    if not matches:
        return [(None, text)]

    chapters: list[tuple[str | None, str]] = []
    head = text[: matches[0][0]].strip()
    if head:
        chapters.append((None, head))

    for i, (pos, title) in enumerate(matches):
        next_pos = matches[i + 1][0] if i + 1 < len(matches) else len(text)
        body = text[pos:next_pos]
        chapters.append((title, body))
    return chapters


_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
_LINE_SPLIT = re.compile(r"(?<=[。！？？！…」』])\s*")


def split_paragraphs(text: str) -> list[str]:
    """把一个章节的正文拆为自然段，再为过长段落做一次软切分。"""
    paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT.split(text) if p.strip()]
    out: list[str] = []
    for p in paragraphs:
        if estimate_tokens(p) <= 1500:
            out.append(p)
            continue
        # 段落过长 → 按句末标点再切
        pieces = [s for s in _LINE_SPLIT.split(p) if s.strip()]
        buf: list[str] = []
        cur_tok = 0
        for s in pieces:
            t = estimate_tokens(s)
            if cur_tok + t > 1500 and buf:
                out.append("".join(buf).strip())
                buf = [s]
                cur_tok = t
            else:
                buf.append(s)
                cur_tok += t
        if buf:
            out.append("".join(buf).strip())
    return out


def make_chunks(
    text: str,
    *,
    target_tokens: int = 4000,
    max_tokens: int = 6000,
    min_tail_tokens: int = 600,
) -> list[Chunk]:
    """主入口：把整本小说切成可翻译的 chunk 列表。

    策略：
    1. 先按章节切。
    2. 章节内按自然段累加直到接近 `target_tokens`；若加入下一段会超过 `max_tokens` 就先收口。
    3. 章节标题与其后续正文绑定到同一个 chunk 的开头。
    4. 末尾不足 `min_tail_tokens` 的小尾巴会回填进前一个 chunk。

    @param {string} text - 整本小说原文。
    @returns {Chunk[]} 切好的 chunk 列表（index 从 0 起）。
    """
    chunks: list[Chunk] = []
    cursor = 0
    chapters = split_chapters(text)

    for chapter_title, body in chapters:
        paragraphs = split_paragraphs(body)
        if not paragraphs:
            continue

        buf: list[str] = []
        buf_tokens = 0
        chunk_chapter = chapter_title

        for para in paragraphs:
            ptok = estimate_tokens(para)
            if buf and buf_tokens + ptok > max_tokens:
                _flush_buf(chunks, buf, buf_tokens, chunk_chapter, text, cursor)
                cursor = chunks[-1].char_end
                buf, buf_tokens = [], 0
                chunk_chapter = None
            buf.append(para)
            buf_tokens += ptok
            if buf_tokens >= target_tokens:
                _flush_buf(chunks, buf, buf_tokens, chunk_chapter, text, cursor)
                cursor = chunks[-1].char_end
                buf, buf_tokens = [], 0
                chunk_chapter = None

        if buf:
            _flush_buf(chunks, buf, buf_tokens, chunk_chapter, text, cursor)
            cursor = chunks[-1].char_end

    # 合并过短的尾巴块到前一个
    if (
        len(chunks) >= 2
        and chunks[-1].token_count < min_tail_tokens
        and chunks[-2].chapter_title == chunks[-1].chapter_title
    ):
        tail = chunks.pop()
        prev = chunks[-1]
        merged_text = prev.text + "\n\n" + tail.text
        chunks[-1] = Chunk(
            index=prev.index,
            text=merged_text,
            char_count=len(merged_text),
            token_count=estimate_tokens(merged_text),
            chapter_title=prev.chapter_title,
            char_start=prev.char_start,
            char_end=tail.char_end,
        )

    for i, c in enumerate(chunks):
        c.index = i
    return chunks


def _flush_buf(
    chunks: list[Chunk],
    buf: list[str],
    buf_tokens: int,
    chapter_title: str | None,
    full_text: str,
    cursor: int,
) -> None:
    """收口当前缓冲区为一个 Chunk。"""
    body = "\n\n".join(buf).strip()
    if not body:
        return
    char_start = full_text.find(buf[0], cursor) if buf else cursor
    if char_start < 0:
        char_start = cursor
    char_end = char_start + len(body)
    chunks.append(
        Chunk(
            index=len(chunks),
            text=body,
            char_count=len(body),
            token_count=buf_tokens,
            chapter_title=chapter_title,
            char_start=char_start,
            char_end=char_end,
        )
    )
