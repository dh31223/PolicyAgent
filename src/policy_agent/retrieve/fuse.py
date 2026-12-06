"""RRF（Reciprocal Rank Fusion）。

三路分数量纲不同（布尔 0/1、BM25 无界、余弦 0~1），只按名次融合，避免归一化：

    score(d) = Σ_c w_c / (k + rank_c(d))

k 取 60 为经验值，用于压平头部差异。
"""

from __future__ import annotations

from policy_agent.retrieve.types import Hit


def rrf(channel_hits: dict[str, list[Hit]], k: int = 60,
        weights: dict[str, float] | None = None) -> list[Hit]:
    weights = weights or {}
    scores: dict[str, float] = {}
    first_source: dict[str, str] = {}

    for name, hits in channel_hits.items():
        w = weights.get(name, 1.0)
        for rank, h in enumerate(hits, start=1):
            scores[h.chunk_id] = scores.get(h.chunk_id, 0.0) + w / (k + rank)
            first_source.setdefault(h.chunk_id, name)

    ordered = sorted(scores.items(), key=lambda x: -x[1])
    return [
        Hit(cid, round(score, 6), f"rrf:{first_source[cid]}", rank=i)
        for i, (cid, score) in enumerate(ordered, start=1)
    ]
