"""重排（rerank）接口。

签名直接对齐 `retrieve/types.py` 里的 `Reranker` 协议，所以可以这样接：

    retriever = HybridRetriever(chunks, store=store, embedder=emb.encode_query,
                                reranker=RerankClient())

为什么重排值得做：我们的检索单元中位只有 99 字，短文本上 embedding 的区分度有限；
cross-encoder 把「问题 + 条款」拼在一起编码，判断相关性准得多。

设计取舍：
  - 失败不中断检索。重试 3 次仍失败就退回原顺序并打 warning，
    宁可少一层精排，也不要让整次问答挂掉。
  - 文档截断。单条太长会让请求体爆掉，默认截到 1500 字。
"""

from __future__ import annotations

import logging

import httpx

from policy_agent.config import (
    RERANK_API_KEY,
    RERANK_BASE_URL,
    RERANK_MODEL,
    RERANK_PATH,
    RERANK_STYLE,
)
from policy_agent.retrieve.types import Hit

logger = logging.getLogger(__name__)

_MAX_DOC_CHARS = 1500
_BATCH = 64
_RETRIES = 3


def _join_url(base: str, path: str) -> str:
    """拼出 rerank 的完整 URL。

    三种常见形态：
        base=https://api.x.cn/v1    path=/v1/rerank  → https://api.x.cn/v1/rerank
        base=https://api.x.cn       path=/v1/rerank  → https://api.x.cn/v1/rerank
        base=.../text-rerank/text-rerank（本身就是完整端点）→ 原样使用

    百炼/通义的 RERANK_BASE_URL 属于第三种，再拼一次就是 400。
    """
    base = base.rstrip("/")
    if base.lower().endswith("rerank") or "/services/rerank" in base:
        return base
    if path.startswith("/v1/") and base.endswith("/v1"):
        return base + path[3:]
    return base + path


def _resolve_style(style: str, url: str) -> str:
    """请求体格式：DashScope 和 Cohere 风格的字段结构完全不同，必须区分。"""
    if style in ("cohere", "dashscope"):
        return style
    if "/services/rerank" in url or "dashscope" in url or "aliyuncs" in url:
        return "dashscope"
    return "cohere"


class RerankClient:
    def __init__(self, model: str = RERANK_MODEL, api_key: str = RERANK_API_KEY,
                 base_url: str | None = RERANK_BASE_URL, path: str = RERANK_PATH,
                 style: str = RERANK_STYLE, timeout: int = 30,
                 max_doc_chars: int = _MAX_DOC_CHARS,
                 http_client: httpx.Client | None = None):
        if not model:
            raise ValueError("RERANK_MODEL 为空，请先配置 .env")
        if not base_url:
            raise ValueError("RERANK_BASE_URL 为空，请先配置 .env")

        self.model = model
        self.url = _join_url(base_url, path)
        self.style = _resolve_style(style, self.url)
        self.max_doc_chars = max_doc_chars
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        self._client = http_client or httpx.Client(timeout=timeout)

    # ---------------- 对外 ----------------

    def __call__(self, query: str, candidates: list[tuple[Hit, str]],
                 top_k: int) -> list[Hit]:
        if not candidates:
            return []

        ranked: list[tuple[float, Hit]] = []
        for start in range(0, len(candidates), _BATCH):
            batch = candidates[start:start + _BATCH]
            scored = self._rerank_batch(query, batch)
            if scored is None:                     # 这一批彻底失败
                return [h for h, _ in candidates][:top_k]
            ranked.extend(scored)

        ranked.sort(key=lambda x: -x[0])
        return [
            Hit(h.chunk_id, round(score, 6), "rerank", rank=i)
            for i, (score, h) in enumerate(ranked[:top_k], start=1)
        ]

    def close(self) -> None:
        self._client.close()

    # ---------------- 内部 ----------------

    def _rerank_batch(self, query: str,
                      batch: list[tuple[Hit, str]]) -> list[tuple[float, Hit]] | None:
        documents = [text[:self.max_doc_chars] for _, text in batch]
        payload = self._build_payload(query, documents)
        for attempt in range(_RETRIES):
            try:
                resp = self._client.post(self.url, json=payload, headers=self._headers)
                resp.raise_for_status()
                return self._map(resp.json(), batch)
            except Exception as exc:  # noqa: BLE001 - 网络/限流/格式错误都重试
                logger.warning("rerank 第 %d 次失败: %s", attempt + 1, exc)
        return None

    def _build_payload(self, query: str, documents: list[str]) -> dict:
        if self.style == "dashscope":
            # 百炼 / 通义：query 和 documents 装在 input 里，参数装在 parameters 里
            return {
                "model": self.model,
                "input": {"query": query, "documents": documents},
                "parameters": {"return_documents": False, "top_n": len(documents)},
            }
        # Cohere / Jina / SiliconFlow 等：平铺
        return {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": len(documents),
            "return_documents": False,
        }

    @staticmethod
    def _map(data: dict, batch: list[tuple[Hit, str]]) -> list[tuple[float, Hit]]:
        """兼容两种返回体：
        Cohere 风格  {"results":[{"index":i,"relevance_score":s}]}
        DashScope    {"output":{"results":[{"index":i,"relevance_score":s}]}}"""
        container = data.get("output") if isinstance(data.get("output"), dict) else data
        items = container.get("results") or container.get("data") or []
        out: list[tuple[float, Hit]] = []
        for item in items:
            idx = item.get("index")
            if idx is None or not (0 <= idx < len(batch)):
                continue
            score = item.get("relevance_score", item.get("score", 0.0))
            out.append((float(score), batch[idx][0]))

        if not out:   # 返回体不合预期：保持原顺序，别把候选丢了
            return [(0.0, h) for h, _ in batch]
        return out
