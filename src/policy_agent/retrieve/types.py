"""检索层的公共类型与契约。

Milvus 后端只需要实现 `VectorStore` 这一个 Protocol：三个方法。
其余通道（条款号精确匹配、BM25）和应用层编排都在这里之外，互不依赖。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Filters:
    """检索过滤条件。

    这些字段全部来自 chunk metadata，必须在**召回时**下推，
    不能检索后再过滤——后过滤会把 top-k 直接裁空。
    """
    company: str | None = None
    doc_type: str | None = None
    version: str | None = None
    clause_no: int | None = None
    as_of: str | None = None      # 只看生效日 <= as_of 的版本（时间旅行检索）


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    score: float
    source: str                   # "exact" / "bm25" / "dense"
    rank: int = 0                 # 通道内名次，从 1 开始；RRF 只吃这个

    def with_rank(self, rank: int) -> Hit:
        return Hit(self.chunk_id, self.score, self.source, rank)


class VectorStore(Protocol):
    """Milvus 侧要满足的最小契约。

    实现要点：
      - add() 里把 chunk["content"] 送 embedding，向量和 metadata 一起入库
      - search() 的 filters 必须下推成 Milvus 的 filter 表达式，
        不要让调用方拿到结果再筛
      - 返回的 Hit.source 固定填 "dense"
    """

    def add(self, chunks: Sequence[dict]) -> None: ...

    def search(self, vector: Sequence[float], top_k: int,
               flt: Filters | None = None) -> list[Hit]: ...

    def count(self) -> int: ...


class Reranker(Protocol):
    """重排器：拿 query 和候选（含全文），返回按相关性重排后的 Hit。"""

    def __call__(self, query: str, candidates: list[tuple[Hit, str]],
                 top_k: int) -> list[Hit]: ...


def matches(meta: dict, flt: Filters | None) -> bool:
    """应用层过滤：给 BM25 / 精确通道复用。"""
    if flt is None:
        return True
    if flt.company and meta.get("company") != flt.company:
        return False
    if flt.doc_type and meta.get("doc_type") != flt.doc_type:
        return False
    if flt.version and meta.get("version") != flt.version:
        return False
    if flt.clause_no is not None and meta.get("clause_no") != flt.clause_no:
        return False
    if flt.as_of and str(meta.get("version") or "") > flt.as_of:
        return False
    return True
