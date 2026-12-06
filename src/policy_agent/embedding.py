"""向量化客户端。

为什么单独一个模块，而不是写在 MilvusStore 里：
    入库（add）和查询（search）必须用**同一个模型、同一个维度**。
    如果两边各 new 一个客户端，模型名或维度一旦不一致，库里的向量和查询向量
    就处在两个空间里——检索不会报错，只会莫名其妙地差。把模型收敛成一个类、
    一个实例，两边共用，是唯一可靠的做法。

配置走 .env（见 .env.example）：
    EMBED_MODEL / EMBED_BASE_URL / EMBED_API_KEY / EMBED_DIM
"""

from __future__ import annotations

import time
from collections.abc import Sequence

from openai import OpenAI

from policy_agent.config import (
    EMBED_API_KEY,
    EMBED_BASE_URL,
    EMBED_BATCH_SIZE,
    EMBED_DIM,
    EMBED_MODEL,
)

BATCH_SIZE = EMBED_BATCH_SIZE      # 默认 16；各家上限不同（实测百炼 embedding 最多 20）
MAX_RETRIES = 3


class Embedder:
    """OpenAI 兼容的 embeddings 接口。

    用法：
        emb = Embedder()
        vectors = emb.encode(["条款一", "条款二"])      # 入库
        qv = emb.encode_query("对外担保谁审批")         # 查询

    把 `emb.encode_query` 传给 HybridRetriever 即可：
        HybridRetriever(chunks, store=store, embedder=emb.encode_query)
    """

    def __init__(self, model: str = EMBED_MODEL, api_key: str = EMBED_API_KEY,
                 base_url: str | None = EMBED_BASE_URL,
                 expected_dim: int | None = EMBED_DIM,
                 batch_size: int = BATCH_SIZE, query_prefix: str = ""):
        if not model:
            raise ValueError("EMBED_MODEL 为空，请先在 .env 里配置向量模型")
        if not api_key:
            raise ValueError("EMBED_API_KEY 为空，请先在 .env 里配置")

        self.model = model
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self._expected_dim = expected_dim or None
        self._dim: int | None = None
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    # ---------------- 对外 ----------------

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """文档侧向量化。自动分批。"""
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._encode_batch(list(texts[start:start + self.batch_size])))
        self._check_dim(vectors)
        return vectors

    def encode_query(self, text: str) -> list[float]:
        """查询侧向量化。

        有些模型（BGE 系列）要求查询加指令前缀，否则查询和文档的向量分布不对齐。
        需要时把 query_prefix 传进构造函数，这里会自动拼上。
        """
        return self.encode([self.query_prefix + text])[0]

    def __call__(self, text: str) -> list[float]:
        return self.encode_query(text)

    @property
    def dim(self) -> int:
        """真实维度。未配置 EMBED_DIM 时会**探测一次**（多花一次 API 调用）。

        维度必须在建集合之前确定，而各家模型（1024/768/1536/2048）不统一，
        猜错的代价是整个集合作废，所以宁可探测。
        """
        if self._dim is None:
            self.encode(["dimension probe"])
        return int(self._dim or 0)

    # ---------------- 内部 ----------------

    def _encode_batch(self, batch: list[str]) -> list[list[float]]:
        last: Exception | None = None
        for attempt in range(MAX_RETRIES):
            try:
                resp = self._client.embeddings.create(model=self.model, input=batch)
                # 服务端不保证返回顺序，按 index 排回去
                ordered = sorted(resp.data, key=lambda d: d.index)
                return [d.embedding for d in ordered]
            except Exception as exc:  # noqa: BLE001 - 网络/限流一律重试
                last = exc
                # 批量上限错误：不同服务商上限不同（百炼是 20），对半拆开重试。
                # 写死一个"安全值"迟早会撞墙，自适应更可靠。
                if len(batch) > 1 and _is_batch_size_error(exc):
                    mid = len(batch) // 2
                    return (self._encode_batch(batch[:mid])
                            + self._encode_batch(batch[mid:]))
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"embedding 失败（{len(batch)} 条）: {last}") from last

    def _check_dim(self, vectors: list[list[float]]) -> None:
        if not vectors:
            return
        got = len(vectors[0])
        if self._dim is None:
            self._dim = got
        if self._expected_dim and got != self._expected_dim:
            raise ValueError(
                f"向量维度不一致：模型实际输出 {got} 维，配置里写的是 {self._expected_dim} 维。"
                f"请把 .env 的 EMBED_DIM 改成 {got}，并重建集合（旧向量无法混用）。")


def _is_batch_size_error(exc: Exception) -> bool:
    """判断是不是"批量太大"这一类错误。

    各家措辞不同（"batch size is invalid, it should not be larger than 20"
    / "too many inputs"），统一按关键词粗判；判错也只是多拆几次，不会丢数据。
    """
    msg = str(exc).lower()
    return "batch" in msg and ("size" in msg or "larger" in msg or "too many" in msg)
