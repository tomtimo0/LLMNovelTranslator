"""术语表管理：抽取、合并、持久化。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .llm import LLMClient
from .prompts import build_glossary_messages
from .utils import extract_first_json, get_logger

logger = get_logger()


VALID_CATEGORIES = {
    "人物",
    "地名",
    "组织",
    "称谓",
    "招式/技能",
    "物品",
    "世界观",
    "其他",
}


class Glossary:
    """术语表：以"原文写法"为主键的 dict。"""

    def __init__(self, data: dict[str, dict] | None = None) -> None:
        self._data: dict[str, dict] = {}
        if data:
            for src, entry in data.items():
                self._data[src] = self._normalize_entry(src, entry)

    # ------------------------------------------------------------------
    # 基础访问
    # ------------------------------------------------------------------

    @property
    def data(self) -> dict[str, dict]:
        """只读视图。"""
        return self._data

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def to_dict(self) -> dict[str, dict]:
        """导出为可序列化的 dict。"""
        return dict(self._data)

    # ------------------------------------------------------------------
    # 序列化
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """以 UTF-8 JSON 持久化术语表。"""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Glossary":
        """从 JSON 文件载入，文件不存在则返回空表。"""
        p = Path(path)
        if not p.exists():
            return cls()
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logger.warning("术语表 %s 解析失败，作为空表使用。", p)
            return cls()
        if not isinstance(data, dict):
            return cls()
        return cls(data)

    # ------------------------------------------------------------------
    # 合并 / 抽取
    # ------------------------------------------------------------------

    def merge_entries(self, entries: list[dict]) -> tuple[int, int]:
        """把若干条目合并入术语表。

        @param {Array<dict>} entries - 形如 [{source, target, category, reading, note}, ...]
        @returns {[number, number]} (新增条数, 更新条数)
        """
        added = updated = 0
        for raw in entries:
            if not isinstance(raw, dict):
                continue
            src = (raw.get("source") or "").strip()
            tgt = (raw.get("target") or "").strip()
            if not src or not tgt:
                continue
            entry = self._normalize_entry(src, raw)
            if src in self._data:
                existing = self._data[src]
                if existing == entry:
                    continue
                merged = {**existing}
                # target 以新值优先（更接近最新译法），但旧译名保留到 note 末尾以便审校
                if entry["target"] and entry["target"] != existing.get("target"):
                    old_t = existing.get("target")
                    merged["target"] = entry["target"]
                    if old_t and old_t not in (entry.get("note") or ""):
                        prev_note = (merged.get("note") or "").strip()
                        merged["note"] = (
                            f"{prev_note}；旧译名={old_t}" if prev_note else f"旧译名={old_t}"
                        )
                for k in ("category", "reading", "note"):
                    if entry.get(k) and not existing.get(k):
                        merged[k] = entry[k]
                self._data[src] = merged
                updated += 1
            else:
                self._data[src] = entry
                added += 1
        return added, updated

    @staticmethod
    def _normalize_entry(src: str, raw: dict[str, Any]) -> dict[str, Any]:
        cat = (raw.get("category") or "其他").strip()
        if cat not in VALID_CATEGORIES:
            cat = "其他"
        return {
            "source": src,
            "target": (raw.get("target") or "").strip(),
            "category": cat,
            "reading": (raw.get("reading") or "").strip(),
            "note": (raw.get("note") or "").strip(),
        }


# ---------------------------------------------------------------------------
# 抽取器
# ---------------------------------------------------------------------------


def extract_glossary_via_llm(
    client: LLMClient,
    *,
    source: str,
    target: str,
    glossary: Glossary,
) -> list[dict]:
    """让 LLM 从一对原文/译文中抽取新增/修订的术语条目。

    @returns {Array<dict>} 标准化后可直接传给 `Glossary.merge_entries` 的条目列表；
                            若解析失败返回空列表。
    """
    messages = build_glossary_messages(
        source=source,
        target=target,
        existing=glossary.to_dict(),
    )
    resp = client.chat(
        messages,
        temperature=0.2,
        top_p=0.9,
        stream=False,
        max_tokens=4000,
    )
    obj = extract_first_json(resp.content)
    if not obj:
        logger.warning("术语抽取返回不可解析；原文片段长度=%d", len(source))
        return []
    entries = obj.get("entries") if isinstance(obj, dict) else None
    if not isinstance(entries, list):
        return []
    return entries
