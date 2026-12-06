"""条款号精确通道。

为什么必须有这条通道：问"第三十七条怎么规定的"时，向量检索和 BM25 都可能
把"第三十七条"当成普通词，召回到别的文件里同号但无关的条款。
编号是**结构化标识**，不是语义，应该走精确索引而不是相似度。

这条通道的召回是确定性的：命中就是 1.0，不命中就是 0。
"""

from __future__ import annotations

import re

from policy_agent.ingest.parse import cn2int
from policy_agent.retrieve.types import Filters, Hit, matches

RE_CLAUSE_IN_QUERY = re.compile(r"第\s*([〇零一二三四五六七八九十百千\d]+)\s*条")
RE_CHAPTER_IN_QUERY = re.compile(r"第\s*([〇零一二三四五六七八九十百千\d]+)\s*章")


class ExactIndex:
    """条款号 → chunk 的倒排。数据量小（几千条），内存里直接建。"""

    def __init__(self, chunks: list[dict]):
        self._by_clause: dict[int, list[dict]] = {}
        self._by_chapter: dict[int, list[dict]] = {}
        for c in chunks:
            meta = c["metadata"]
            self._by_clause.setdefault(meta["clause_no"], []).append(c)
            if meta.get("chapter_no"):
                self._by_chapter.setdefault(meta["chapter_no"], []).append(c)

    @staticmethod
    def parse_query(query: str) -> tuple[int | None, int | None]:
        """从问句里抠出条号 / 章号。"""
        clause = RE_CLAUSE_IN_QUERY.search(query)
        chapter = RE_CHAPTER_IN_QUERY.search(query)
        return (
            cn2int(clause.group(1)) if clause else None,
            cn2int(chapter.group(1)) if chapter else None,
        )

    def search(self, query: str, top_k: int = 10,
               flt: Filters | None = None) -> list[Hit]:
        clause_no, chapter_no = self.parse_query(query)

        bucket: list[dict] = []
        bonus = 0.0
        if clause_no:
            bucket = self._by_clause.get(clause_no, [])
            bonus = 1.0
        elif chapter_no:
            # 问"第X章"：把整章条款按编号顺序返回，供模型概括
            bucket = sorted(self._by_chapter.get(chapter_no, []),
                            key=lambda c: (c["metadata"]["clause_no"],
                                           c["metadata"].get("part", 1)))
            bonus = 0.6

        hits = [
            Hit(c["chunk_id"], bonus, "exact")
            for c in bucket
            if matches(c["metadata"], flt)
        ]
        return [h.with_rank(i) for i, h in enumerate(hits[:top_k], start=1)]
