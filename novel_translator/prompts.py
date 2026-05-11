"""提示词模板：翻译 / 摘要 / 术语抽取。

设计上参考了「赛博酒馆」预设里针对 DeepSeek 的几个常见手法：
1. 使用稳定的 XML 风格标签包裹各段上下文（<术语表> / <历史摘要> / <近文原文> / <近文译文> / <本次原文>）；
2. 给模型一个明确的"任务介绍 → 资料 → 当前任务"三段式信息结构；
3. 总结提示词模仿预设里的"📙大总结助手"——客观、按时序、不评判、不修饰。

每个 build_xxx() 都返回 OpenAI 风格的 messages 列表。
"""

from __future__ import annotations

import json
from typing import Iterable

from .style_cards import get_style_card


# ---------------------------------------------------------------------------
# 公用：把术语表序列化为提示词友好的字符串
# ---------------------------------------------------------------------------


def format_glossary(glossary: dict[str, dict]) -> str:
    """把术语表 dict 渲染为一段紧凑可读的列表。"""
    if not glossary:
        return "（暂无术语，请在翻译中遇到关键名词时自行斟酌；保持后续一致即可。）"
    lines: list[str] = []
    by_cat: dict[str, list[tuple[str, dict]]] = {}
    for src, entry in glossary.items():
        cat = entry.get("category") or "其他"
        by_cat.setdefault(cat, []).append((src, entry))

    cat_order = ["人物", "地名", "组织", "称谓", "招式/技能", "物品", "世界观", "其他"]
    for cat in cat_order + [c for c in by_cat if c not in cat_order]:
        if cat not in by_cat:
            continue
        lines.append(f"【{cat}】")
        for src, entry in by_cat[cat]:
            tgt = entry.get("target", "")
            note = entry.get("note") or ""
            reading = entry.get("reading") or ""
            extras = []
            if reading:
                extras.append(f"读音={reading}")
            if note:
                extras.append(note)
            tail = f"  // {' ; '.join(extras)}" if extras else ""
            lines.append(f"- {src} → {tgt}{tail}")
    return "\n".join(lines)


def format_recent_window(pairs: Iterable[tuple[str, str]]) -> tuple[str, str]:
    """把最近若干 (原文, 译文) 对渲染为两块文本（用于注入风格/语气一致性）。"""
    src_parts: list[str] = []
    tgt_parts: list[str] = []
    for i, (s, t) in enumerate(pairs, 1):
        src_parts.append(f"— 片段{i} —\n{s.strip()}")
        tgt_parts.append(f"— 片段{i} —\n{t.strip()}")
    if not src_parts:
        return "（无）", "（无）"
    return "\n\n".join(src_parts), "\n\n".join(tgt_parts)


# ---------------------------------------------------------------------------
# 翻译提示词
# ---------------------------------------------------------------------------

TRANSLATOR_SYSTEM = """\
你是一位资深的{source_language}→{target_language}文学翻译家，长期为出版社翻译长篇小说。
你的工作模式：
- 始终以"忠实 + 通顺 + 文学性"为目标。在三者冲突时，倾向忠实；但绝不输出生硬翻译腔。
- 严格保留原文的叙事人称、视角、时态隐含信息与场景顺序，不擅自增删情节。
- 角色名、地名、专有名词，全程与<术语表>保持一致；术语表里没有但反复出现的名词，要给出稳定、好记、符合作品语气的中文译名。
- 不输出任何与译文无关的解释、注释、标签、Markdown 装饰。
- 单次输出可以很长（数万字也可），不要因为内容长度而压缩、概括或省略。

{style_card}

<格式要求>
- 仅输出译文正文。不要前言、不要"以下是译文："这类引导语。
- 段落结构与原文一致：原文一段，译文也一段；保留原有的空行。
- 对白行用中文引号「」或""，按原作风格保持一致即可；不要混用。
- 保留原文中出现的引号、破折号、省略号等修辞标点的语义。
- 涉及拟声词、感叹词，用恰当的中文等价表达，不直接保留原文假名。
- 章节/节标题（如"第X章 XX"、"プロローグ"、"Chapter N: XX"）必须翻译成{target_language}并独立成行，保持与原章节编号一致。不得原样保留原文标题。
</格式要求>
"""


TRANSLATOR_USER_TEMPLATE = """\
下面是你完成本次翻译需要的全部资料和当前任务。请仔细通读后给出译文。

<术语表>
{glossary}
</术语表>

<历史摘要>
{summary}
</历史摘要>

<近文原文>
{recent_src}
</近文原文>

<近文译文>
{recent_tgt}
</近文译文>

<当前任务>
请将下面 <本次原文> 之间的内容完整翻译为{target_language}。
- 不要添加或删减情节，不要总结，不要二次创作。
- 全文译完为止；若内容很长，请连续输出直到结尾。
- 章节标题若出现在原文，请同样翻译成中文并独立成行。
{chapter_hint}</当前任务>

<本次原文>
{source_text}
</本次原文>"""


def build_translation_messages(
    *,
    source_text: str,
    source_language: str,
    target_language: str,
    style_card_name: str,
    glossary: dict[str, dict],
    summary: str,
    recent_pairs: list[tuple[str, str]],
    chapter_title: str | None = None,
) -> list[dict]:
    """构造一次翻译调用的 messages。"""
    recent_src, recent_tgt = format_recent_window(recent_pairs)
    chapter_hint = (
        f"- 当前分块属于章节《{chapter_title}》。如该章节标题恰好出现在本次原文开头，请翻译它。\n"
        if chapter_title
        else ""
    )
    system = TRANSLATOR_SYSTEM.format(
        source_language=source_language,
        target_language=target_language,
        style_card=get_style_card(style_card_name),
    )
    user = TRANSLATOR_USER_TEMPLATE.format(
        glossary=format_glossary(glossary),
        summary=summary.strip() or "（暂无；这是本书的开头部分。）",
        recent_src=recent_src,
        recent_tgt=recent_tgt,
        target_language=target_language,
        chapter_hint=chapter_hint,
        source_text=source_text,
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


# ---------------------------------------------------------------------------
# 摘要提示词（参考预设的「📙大总结助手」）
# ---------------------------------------------------------------------------

SUMMARY_SYSTEM = """\
你是一位严谨的小说编辑助理。你的任务是把长段小说原文/译文压缩成一份"剧情备忘录"，
供翻译流水线在后续章节继续保持上下文一致时检索使用。

要求：
- 仅陈述客观事实，不加评判、不修饰、不预测、不引申。
- 按时间/逻辑顺序组织信息，理顺时间线。
- 保留所有关键事件、转折点、人物入场/退场、场景切换、关键道具与悬念点。
- 对每个出场人物，简短记录其当下处境、关系、目标。
- 省略无意义的细节描写、风景白描、口头禅。
- 使用紧凑、信息密度高的中文条目（每条 ≤ 60 字）。
- 输出格式：见下方"输出模板"，不输出任何与之无关的文字。
"""

SUMMARY_USER_TEMPLATE = """\
请基于下方<待摘要内容>，更新或生成一份"剧情备忘录"。

<已有摘要>
{prev_summary}
</已有摘要>

<待摘要内容>
{content}
</待摘要内容>

<输出模板>
【时间线】
- ……
- ……

【主要人物及现状】
- 人物A：……
- 人物B：……

【未决悬念 / 伏笔】
- ……

【最近一次场景与状态】
- 地点：……
- 时间：……
- 在场人物：……
- 剧情进度：……（一两句话）
</输出模板>"""


def build_summary_messages(*, content: str, prev_summary: str) -> list[dict]:
    """构造摘要调用的 messages。"""
    return [
        {"role": "system", "content": SUMMARY_SYSTEM},
        {
            "role": "user",
            "content": SUMMARY_USER_TEMPLATE.format(
                prev_summary=prev_summary.strip() or "（无）",
                content=content,
            ),
        },
    ]


# ---------------------------------------------------------------------------
# 术语抽取提示词
# ---------------------------------------------------------------------------

GLOSSARY_SYSTEM = """\
你是负责维护小说翻译"术语表"的编辑助理。
你的任务：对照刚刚翻译完成的一对 原文/译文，找出其中**新出现**或**需要更新**的关键名词。

只关注：
- 人物（含主角、配角、提及但未出场的角色）
- 地名 / 组织 / 派别
- 招式 / 技能 / 法术（如有）
- 关键道具 / 设定 / 称号 / 头衔
- 重要世界观词汇

**不要**收录：普通名词、常见动词、形容词、寒暄语、感叹词。

输出严格 JSON 格式，不要任何额外说明或代码围栏。Schema:

{
  "entries": [
    {
      "source": "原文写法（原始语言）",
      "target": "本次译文中的最终译名",
      "category": "人物" | "地名" | "组织" | "称谓" | "招式/技能" | "物品" | "世界观" | "其他",
      "reading": "可选；若是日文，给出罗马音或假名注音，否则空字符串",
      "note": "可选；简短说明，例如身份、性别、与主角关系等"
    }
  ]
}

如果本片段没有任何新术语，返回 {"entries": []}。
"""

GLOSSARY_USER_TEMPLATE = """\
请基于下面这一对最新完成的原文/译文，给出本片段新增或需要修订的术语。

【已有术语（仅供避免重复，不要再次输出已有且无变化的条目）】
{existing}

【原文片段】
{source}

【对应译文】
{target}

请直接返回符合上述 schema 的 JSON。"""


def build_glossary_messages(
    *,
    source: str,
    target: str,
    existing: dict[str, dict],
) -> list[dict]:
    """构造术语抽取调用的 messages。"""
    existing_brief = (
        "\n".join(
            f"- {src} → {entry.get('target', '')}"
            for src, entry in list(existing.items())[:200]
        )
        or "（无）"
    )
    return [
        {"role": "system", "content": GLOSSARY_SYSTEM},
        {
            "role": "user",
            "content": GLOSSARY_USER_TEMPLATE.format(
                existing=existing_brief,
                source=source,
                target=target,
            ),
        },
    ]
