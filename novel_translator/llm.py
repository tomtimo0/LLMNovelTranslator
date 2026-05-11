"""LLM 客户端：DeepSeek（OpenAI 兼容）封装 + token 估算。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from openai import APIError, APITimeoutError, OpenAI, RateLimitError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .config import LLMConfig
from .utils import get_logger, truncate_for_log

logger = get_logger()


# ---------------------------------------------------------------------------
# Token 估算
# ---------------------------------------------------------------------------
# DeepSeek 没有公开 tokenizer。日文/中文常用经验值：
#   - 中日韩字符 1 字 ≈ 1 token
#   - ASCII / 数字 4 字符 ≈ 1 token
# 用 tiktoken 的 cl100k_base 作为快速近似，再对 CJK 做修正。

try:
    import tiktoken

    _enc = tiktoken.get_encoding("cl100k_base")
except Exception:  # pragma: no cover - tiktoken 不可用时降级
    _enc = None


def estimate_tokens(text: str) -> int:
    """对一段文本估算 token 数（带 CJK 修正的近似值）。

    @param {string} text - 待估算文本。
    @returns {number} 估算的 token 数（向上取整）。
    """
    if not text:
        return 0
    if _enc is None:
        cjk = sum(1 for c in text if "\u3000" <= c <= "\u9fff" or "\u3040" <= c <= "\u30ff")
        other = len(text) - cjk
        return cjk + max(1, other // 4)
    tokens = len(_enc.encode(text))
    cjk_count = sum(1 for c in text if "\u3040" <= c <= "\u9fff" or "\u3000" <= c <= "\u303f")
    return int(tokens + cjk_count * 0.2)


def estimate_messages_tokens(messages: list[dict]) -> int:
    """估算整组 messages 的 token 数（含每条 ~4 token 的固定开销）。"""
    total = 0
    for m in messages:
        total += 4
        for v in m.values():
            if isinstance(v, str):
                total += estimate_tokens(v)
    total += 2
    return total


# ---------------------------------------------------------------------------
# 客户端
# ---------------------------------------------------------------------------


@dataclass
class LLMResponse:
    """统一的 LLM 响应结构。"""

    content: str
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None

    @property
    def truncated(self) -> bool:
        """模型是否因为 max_tokens 而被截断。"""
        return self.finish_reason == "length"


class LLMClient:
    """对 OpenAI 兼容 API 的轻量包装，专为 DeepSeek 调用。"""

    def __init__(self, cfg: LLMConfig) -> None:
        if not cfg.api_key:
            raise ValueError(
                "未提供 LLM API Key；请在 .env 中设置 DEEPSEEK_API_KEY，或在配置文件 llm.api_key 中填写。"
            )
        self.cfg = cfg
        self._client = OpenAI(
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            timeout=cfg.request_timeout_s,
        )

    # ------------------------------------------------------------------
    # 公共调用接口
    # ------------------------------------------------------------------

    def chat(
        self,
        messages: list[dict],
        *,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        stream: bool | None = None,
        on_delta: callable | None = None,
    ) -> LLMResponse:
        """发起一次 chat completion 调用，支持流式回调。

        @param {Array<{role, content}>} messages - OpenAI 风格消息列表。
        @param {number|null} temperature - 覆盖默认温度。
        @param {number|null} top_p - 覆盖默认 top_p。
        @param {number|null} max_tokens - 覆盖默认最大输出 token。
        @param {boolean|null} stream - 覆盖默认是否流式。
        @param {Function|null} on_delta - 流式时每收到一段 delta 文本就回调一次（带一个字符串参数）。
        @returns {LLMResponse} 统一封装的响应。
        """
        params = dict(
            model=self.cfg.model,
            messages=messages,
            temperature=self.cfg.temperature if temperature is None else temperature,
            top_p=self.cfg.top_p if top_p is None else top_p,
            max_tokens=self.cfg.max_output_tokens if max_tokens is None else max_tokens,
        )
        use_stream = self.cfg.stream if stream is None else stream

        logger.debug(
            "LLM call model=%s stream=%s msgs=%d est_prompt_tok=%d",
            params["model"],
            use_stream,
            len(messages),
            estimate_messages_tokens(messages),
        )

        if use_stream:
            return self._chat_stream(params, on_delta)
        return self._chat_blocking(params)

    # ------------------------------------------------------------------
    # 内部：阻塞 / 流式
    # ------------------------------------------------------------------

    @retry(
        reraise=True,
        retry=retry_if_exception_type((APITimeoutError, RateLimitError, APIError)),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=2, max=60),
    )
    def _chat_blocking(self, params: dict) -> LLMResponse:
        resp = self._client.chat.completions.create(**params)
        choice = resp.choices[0]
        usage = getattr(resp, "usage", None)
        return LLMResponse(
            content=choice.message.content or "",
            finish_reason=choice.finish_reason,
            prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
            completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
            total_tokens=getattr(usage, "total_tokens", None) if usage else None,
        )

    @retry(
        reraise=True,
        retry=retry_if_exception_type((APITimeoutError, RateLimitError, APIError)),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=2, max=60),
    )
    def _chat_stream(self, params: dict, on_delta: callable | None) -> LLMResponse:
        params = dict(params)
        params["stream"] = True
        params["stream_options"] = {"include_usage": True}

        chunks: list[str] = []
        finish_reason: str | None = None
        prompt_tokens = completion_tokens = total_tokens = None

        for event in self._client.chat.completions.create(**params):
            if not event.choices:
                if getattr(event, "usage", None):
                    u = event.usage
                    prompt_tokens = getattr(u, "prompt_tokens", None)
                    completion_tokens = getattr(u, "completion_tokens", None)
                    total_tokens = getattr(u, "total_tokens", None)
                continue
            choice = event.choices[0]
            delta = getattr(choice, "delta", None)
            if delta and getattr(delta, "content", None):
                piece = delta.content
                chunks.append(piece)
                if on_delta:
                    try:
                        on_delta(piece)
                    except Exception:  # pragma: no cover
                        logger.exception("on_delta 回调异常，已忽略")
            if choice.finish_reason:
                finish_reason = choice.finish_reason

        content = "".join(chunks)
        return LLMResponse(
            content=content,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

    # ------------------------------------------------------------------
    # 调试
    # ------------------------------------------------------------------

    def debug_dump_messages(self, messages: Iterable[dict]) -> None:
        """把 messages 摘要打印到 debug 日志。"""
        for i, m in enumerate(messages):
            logger.debug(
                "  [%d] %s: %s",
                i,
                m.get("role"),
                truncate_for_log(m.get("content", ""), 160),
            )
