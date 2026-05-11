"""通用工具：日志、路径、IO。"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.logging import RichHandler

console = Console()

_LOGGER_NAME = "novel_translator"


def setup_logger(level: str | None = None) -> logging.Logger:
    """初始化全局日志（基于 rich，控制台彩色输出）。

    @param {string|null} level - 日志级别名，留空则读取 LOG_LEVEL 环境变量。
    @returns {logging.Logger} 已配置好的 logger 实例。
    """
    level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(level)

    if not logger.handlers:
        handler = RichHandler(
            console=console,
            rich_tracebacks=True,
            show_time=True,
            show_level=True,
            show_path=False,
            markup=True,
        )
        handler.setFormatter(logging.Formatter("%(message)s", datefmt="[%H:%M:%S]"))
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def get_logger() -> logging.Logger:
    """获取 novel_translator 全局 logger。"""
    return logging.getLogger(_LOGGER_NAME)


# ---------------------------------------------------------------------------
# 文件 IO
# ---------------------------------------------------------------------------


def read_text(path: str | Path) -> str:
    """读取任意常见编码（utf-8 / utf-8-sig / gbk / shift_jis）下的文本文件。

    @param {string|Path} path - 文件路径。
    @returns {string} 文件内容（已转为 str）。
    """
    p = Path(path)
    raw = p.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gbk", "shift_jis", "cp932", "big5"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def write_text(path: str | Path, content: str) -> None:
    """以 UTF-8 写入文件，自动创建父目录。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def append_jsonl(path: str | Path, obj: Any) -> None:
    """追加一行 JSON 到 .jsonl 文件。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def safe_filename(name: str) -> str:
    """清洗成可安全用作目录/文件名的字符串。"""
    name = re.sub(r"[\\/:*?\"<>|\r\n\t]+", "_", name).strip()
    return name or "untitled"


# ---------------------------------------------------------------------------
# 字符串工具
# ---------------------------------------------------------------------------


def strip_code_fence(text: str) -> str:
    """去掉 LLM 输出里可能包裹的 ```...``` 代码围栏。"""
    t = text.strip()
    fence = re.match(r"^```(?:[a-zA-Z0-9_-]+)?\s*\n(.*?)\n```\s*$", t, flags=re.DOTALL)
    if fence:
        return fence.group(1).strip()
    return t


def extract_first_json(text: str) -> Any:
    """尝试从一段可能掺杂解释文字的字符串里抽出第一个合法的 JSON 对象/数组。

    @param {string} text - LLM 返回的文本。
    @returns {any} 解析后的 Python 对象；解析失败返回 None。
    """
    t = strip_code_fence(text)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass

    start_chars = "{["
    for i, ch in enumerate(t):
        if ch in start_chars:
            stack = [ch]
            pairs = {"{": "}", "[": "]"}
            j = i + 1
            in_str = False
            escape = False
            while j < len(t) and stack:
                c = t[j]
                if in_str:
                    if escape:
                        escape = False
                    elif c == "\\":
                        escape = True
                    elif c == '"':
                        in_str = False
                else:
                    if c == '"':
                        in_str = True
                    elif c in "{[":
                        stack.append(c)
                    elif c in "}]":
                        if stack and pairs[stack[-1]] == c:
                            stack.pop()
                        else:
                            break
                j += 1
            if not stack:
                try:
                    return json.loads(t[i:j])
                except json.JSONDecodeError:
                    continue
    return None


def truncate_for_log(text: str, max_len: int = 200) -> str:
    """日志友好的字符串截断。"""
    text = text.replace("\n", "\\n")
    if len(text) <= max_len:
        return text
    return text[:max_len] + f"...<+{len(text) - max_len}chars>"


def ensure_dir(path: str | Path) -> Path:
    """确保目录存在并返回 Path。"""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
