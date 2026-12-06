"""对话模型接口。

只做三件事：一次性补全、流式补全、结构化 JSON 输出。
刻意不封装 agent 逻辑——循环和工具调用是 agent 层的事，模型层只负责"发消息、拿文本"。

配置走 .env（CHAT_MODEL / CHAT_BASE_URL / CHAT_API_KEY，兼容旧的 DS_* 命名）。
"""

from __future__ import annotations

import json
from collections.abc import Iterator

from openai import OpenAI

from policy_agent.config import CHAT_API_KEY, CHAT_BASE_URL, CHAT_MODEL, CHAT_TEMPERATURE


class ChatModel:
    """OpenAI 兼容的 chat 接口（DeepSeek / 通义 / vLLM 都适用）。"""

    def __init__(self, model: str = CHAT_MODEL, api_key: str = CHAT_API_KEY,
                 base_url: str | None = CHAT_BASE_URL,
                 temperature: float = CHAT_TEMPERATURE, timeout: int = 90):
        if not model:
            raise ValueError("CHAT_MODEL 为空（或旧名 DS_MODEL_NAME），请先配置 .env")
        if not api_key:
            raise ValueError("CHAT_API_KEY 为空（或旧名 DS_API_KEY），请先配置 .env")

        self.model = model
        self.temperature = temperature
        self.last_usage: dict | None = None
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    # ---------------- 对外 ----------------

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             tool_choice: str = "auto", **kwargs):
        """返回原始 message 对象（带 tool_calls），给 agent 循环用。

        complete() 只吐文本，工具调用需要拿到 tool_calls 的结构，所以单独开一个方法。
        """
        params: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": kwargs.pop("temperature", self.temperature),
            **kwargs,
        }
        if tools:
            params["tools"] = tools
            params["tool_choice"] = tool_choice

        resp = self._client.chat.completions.create(**params)
        if resp.usage:
            self.last_usage = {
                "prompt": resp.usage.prompt_tokens,
                "completion": resp.usage.completion_tokens,
            }
        return resp.choices[0].message

    def complete(self, prompt: str | list[dict], system: str | None = None,
                 json_mode: bool = False, **kwargs) -> str:
        """一次性补全，返回纯文本。"""
        params = {
            "model": self.model,
            "messages": self._messages(prompt, system),
            "temperature": kwargs.pop("temperature", self.temperature),
            **kwargs,
        }
        if json_mode:
            params["response_format"] = {"type": "json_object"}

        resp = self._client.chat.completions.create(**params)
        if resp.usage:
            self.last_usage = {
                "prompt": resp.usage.prompt_tokens,
                "completion": resp.usage.completion_tokens,
            }
        return resp.choices[0].message.content or ""

    def json(self, prompt: str | list[dict], system: str | None = None,
             **kwargs) -> dict:
        """结构化输出。解析失败时抛 ValueError，别让下游拿到半个 JSON。"""
        raw = self.complete(prompt, system=system, json_mode=True, **kwargs)
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"模型没有返回合法 JSON: {raw[:200]}") from exc

    def stream(self, prompt: str | list[dict], system: str | None = None,
               **kwargs) -> Iterator[str]:
        """流式补全，逐段吐 token（给 SSE 用）。"""
        params = {
            "model": self.model,
            "messages": self._messages(prompt, system),
            "temperature": kwargs.pop("temperature", self.temperature),
            "stream": True,
            **kwargs,
        }
        for chunk in self._client.chat.completions.create(**params):
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta and delta.content:
                yield delta.content

    # ---------------- 内部 ----------------

    @staticmethod
    def _messages(prompt: str | list[dict], system: str | None) -> list[dict]:
        messages: list[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        if isinstance(prompt, str):
            messages.append({"role": "user", "content": prompt})
        else:
            messages.extend(prompt)
        return messages
