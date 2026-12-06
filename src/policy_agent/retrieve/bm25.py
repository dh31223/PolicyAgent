"""中文 BM25（jieba 分词），内存实现。

索引「条号 + 条款正文」，不含上下文前缀：前缀中的公司名、版本在全库重复出现，
会拉低 IDF 的区分度，这类过滤交给 metadata 处理。
"""

from __future__ import annotations

import math
from collections import Counter

from policy_agent.retrieve.types import Filters, Hit, matches

_STOP = set("，。；：！？、（）《》【】“”‘’　 \n\t\r·…")

# 检索场景下的疑问句虚词：对匹配无贡献，却可能因罕见而抬高无关文档的分数。
_QUERY_STOP = {
    "能不能", "可不可以", "是否", "如何", "怎么", "怎样", "什么", "哪些",
    "哪种", "多少", "几个", "别的", "其他", "以及", "并且", "但是", "如果",
    "请问", "一下", "相关", "规定", "内容",
}
_DROP_POS = {"r", "u", "d", "c", "p", "y", "e", "o", "q"}


def tokenize(text: str) -> list[str]:
    """建索引用的分词：只做停用词和单字过滤，保持快。"""
    import jieba

    out: list[str] = []
    for tok in jieba.lcut(text):
        tok = tok.strip().lower()
        if not tok or tok in _STOP:
            continue
        if len(tok) == 1 and not tok.isdigit():
            continue
        out.append(tok)
    return out


def tokenize_query(text: str) -> list[str]:
    """查询分词：在索引分词基础上按词性过滤虚词。

    单字 CJK 一律丢弃，避免口语问句中的"给""做""不""能"灌满 BM25 分数。
    """
    import jieba.posseg as pseg

    out: list[str] = []
    for word, flag in pseg.cut(text):
        tok = word.strip().lower()
        if not tok or tok in _STOP or tok in _QUERY_STOP:
            continue
        if len(tok) == 1 and not tok.isdigit():
            continue
        if flag and flag[0] in _DROP_POS:
            continue
        out.append(tok)
    return out


class BM25Index:
    def __init__(self, chunks: list[dict], k1: float = 1.5, b: float = 0.75):
        self._chunks = chunks
        self._k1, self._b = k1, b
        self._tfs: list[Counter] = []
        self._lens: list[int] = []
        df: Counter = Counter()

        for c in chunks:
            meta = c["metadata"]
            tokens = tokenize(f"{meta['label']} {meta['raw_text']}")
            tf = Counter(tokens)
            self._tfs.append(tf)
            self._lens.append(len(tokens))
            df.update(tf.keys())

        self._n = len(chunks)
        self._avgdl = sum(self._lens) / self._n if self._n else 0.0
        self._idf = {
            term: math.log(1 + (self._n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 30,
               flt: Filters | None = None) -> list[Hit]:
        terms = tokenize_query(query)
        if not terms or not self._n:
            return []

        scored: list[tuple[float, str]] = []
        for i, c in enumerate(self._chunks):
            if not matches(c["metadata"], flt):
                continue
            tf = self._tfs[i]
            dl = self._lens[i] or 1
            score = 0.0
            for t in terms:
                f = tf.get(t)
                if not f:
                    continue
                idf = self._idf.get(t, 0.0)
                score += idf * (f * (self._k1 + 1)) / (
                    f + self._k1 * (1 - self._b + self._b * dl / self._avgdl))
            if score > 0:
                scored.append((score, c["chunk_id"]))

        scored.sort(key=lambda x: -x[0])
        return [Hit(cid, round(s, 4), "bm25", rank=i)
                for i, (s, cid) in enumerate(scored[:top_k], start=1)]
