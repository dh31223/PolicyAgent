"""RRF（Reciprocal Rank Fusion）。

为什么这里特别适合 RRF，而不是加权求和：
  三路分数的量纲根本不一致——精确匹配是 0/0.6/1.0 的布尔，BM25 是 0~30 的
  无界值，余弦相似度是 0~1。做归一化是伪科学（min-max 依赖候选集，
  z-score 假设分布），而 RRF 只用**名次**，天然免疫量纲问题。

    score(d) = Σ_c  w_c / (k + rank_c(d))

k 取 60 是论文里的经验值，作用是压平头部差异，避免单一通道的第 1 名垄断。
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
