"""检索编排：三路召回 → RRF → 重排 → 父块回填。

exact 负责条款号（标识符，不走向量），bm25 负责术语精确匹配，dense 负责同义改写。
编排层只依赖 `types.VectorStore` 协议，替换向量库不影响本文件。
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from policy_agent.retrieve.bm25 import BM25Index
from policy_agent.retrieve.exact import ExactIndex
from policy_agent.retrieve.fuse import rrf
from policy_agent.retrieve.types import Filters, Hit, Reranker, VectorStore


def load_chunks(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@dataclass
class RetrievalResult:
    hits: list[Hit]
    per_channel: dict[str, int]
    full_text: dict[str, str]
    chunks: dict[str, dict] = field(default_factory=dict)

    def render(self, n: int = 5) -> str:
        lines = [f"通道: {self.per_channel}"]
        for h in self.hits[:n]:
            meta = self.chunks.get(h.chunk_id, {}).get("metadata", {})
            lines.append(
                f"[{h.rank}] {h.source} {h.score:.4f} | "
                f"{meta.get('company','')}《{meta.get('doc_type_label','')}》"
                f"({meta.get('version','')}) {meta.get('label','')} p{meta.get('page','')}")
            lines.append("    " + self.full_text.get(h.chunk_id, "")[:100])
        return "\n".join(lines)


class HybridRetriever:
    def __init__(self, chunks: list[dict], store: VectorStore | None = None,
                 embedder: Callable[[str], Sequence[float]] | None = None,
                 reranker: Reranker | None = None, rrf_k: int = 60,
                 weights: dict[str, float] | None = None):
        self.chunks = chunks
        self.by_id = {c["chunk_id"]: c for c in chunks}
        self.exact = ExactIndex(chunks)
        self.bm25 = BM25Index(chunks)
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.weights = weights
        self._clause_text = self._build_clause_text()

    def _build_clause_text(self) -> dict[str, str]:
        """clause_id → 完整条款正文（长条款被切过，要拼回去）。"""
        parts: dict[str, list[tuple[int, str]]] = {}
        for c in self.chunks:
            meta = c["metadata"]
            parts.setdefault(meta["clause_id"], []).append(
                (meta.get("part", 1), meta["raw_text"]))
        return {cid: "".join(t for _, t in sorted(v)) for cid, v in parts.items()}

    def full_text(self, chunk_id: str) -> str:
        meta = self.by_id[chunk_id]["metadata"]
        return self._clause_text.get(meta["clause_id"], meta["raw_text"])

    def search(self, query: str, flt: Filters | None = None, top_k: int = 8,
               channel_k: int = 30, use_dense: bool = True) -> RetrievalResult:
        channels: dict[str, list[Hit]] = {}

        exact_hits = self.exact.search(query, channel_k, flt)
        if exact_hits:
            channels["exact"] = exact_hits

        bm25_hits = self.bm25.search(query, channel_k, flt)
        if bm25_hits:
            channels["bm25"] = bm25_hits

        if use_dense and self.store is not None and self.embedder is not None:
            try:
                dense_hits = self.store.search(self.embedder(query), channel_k, flt)
            except Exception:  # noqa: BLE001 - 稠密通道失败不该拖垮整次检索
                dense_hits = []
            if dense_hits:
                channels["dense"] = dense_hits

        fused = rrf(channels, k=self.rrf_k, weights=self.weights)

        if self.reranker is not None and fused:
            cands = [(h, self.full_text(h.chunk_id)) for h in fused[:max(top_k * 3, 20)]]
            fused = self.reranker(query, cands, top_k)

        final = fused[:top_k]
        return RetrievalResult(
            hits=final,
            per_channel={k: len(v) for k, v in channels.items()},
            full_text={h.chunk_id: self.full_text(h.chunk_id) for h in final},
            chunks={h.chunk_id: self.by_id[h.chunk_id] for h in final},
        )
