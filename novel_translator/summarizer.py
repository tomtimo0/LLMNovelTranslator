"""上下文摘要器：把老旧的原/译文对压缩为剧情备忘录。"""

from __future__ import annotations

from .llm import LLMClient, estimate_tokens
from .prompts import build_summary_messages
from .utils import get_logger

logger = get_logger()


def summarize_history(
    client: LLMClient,
    *,
    prev_summary: str,
    pairs: list[tuple[str, str]],
) -> str:
    """把若干 (原文, 译文) 对滚动并入旧摘要，得到新的剧情备忘录。

    我们只把"译文"喂给摘要器（译文已经是目标语言，对后续模型更友好；
    若译文不存在则退回到原文）。

    @param {string} prev_summary - 已有的摘要文本（可能为空）。
    @param {Array<[string, string]>} pairs - 需要折叠的 (原文, 译文) 对。
    @returns {string} 新摘要（剧情备忘录）。
    """
    if not pairs:
        return prev_summary

    body_parts: list[str] = []
    for i, (src, tgt) in enumerate(pairs, 1):
        body = (tgt or src).strip()
        if body:
            body_parts.append(f"— 片段{i} —\n{body}")
    content = "\n\n".join(body_parts)
    if not content:
        return prev_summary

    messages = build_summary_messages(content=content, prev_summary=prev_summary)
    resp = client.chat(
        messages,
        temperature=0.3,
        top_p=0.9,
        stream=False,
        max_tokens=4000,
    )
    new_summary = resp.content.strip()
    if not new_summary:
        logger.warning("摘要返回为空，沿用旧摘要。")
        return prev_summary

    logger.info(
        "摘要刷新：旧%dtok → 新%dtok（吃掉 %d 对原/译文）",
        estimate_tokens(prev_summary),
        estimate_tokens(new_summary),
        len(pairs),
    )
    return new_summary
