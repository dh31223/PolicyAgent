"""中文 BM25（jieba 分词），纯内存实现。

为什么不用向量库自带的稀疏索引：
  条款号、公司名、"监事会"这类术语靠的是**精确词频**，不是语义相似度。
  5090 条数据量下，内存 BM25 一次查询几毫秒，比调服务还快，也便于离线评测。

索引的是「条号 + 条款正文」，不含上下文前缀：
  前缀里的公司名/版本会污染 IDF——5090 条里 1439 条都写着"晋西车轴"，
  这个词的区分度应该由 metadata 过滤来承担，而不是让 BM25 去学。
"""

from __future__ import annotations

import math
from collections import Counter

from policy_agent.retrieve.types import Filters, Hit, matches

_STOP = set("，。；：！？、（）《》【】“”‘’　 \n\t\r·…")

# 疑问句里的虚词对检索零贡献，却可能恰好是罕见词，把无关文档顶上来。
# 实测：问"能不能给别的公司做担保"，jieba 把"同类别 的"切出了"别的"，
# idf 7.28，单这一个词就把股份发行条款顶到第一位。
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
    """查询用的分词：额外按词性过滤虚词。

    单字 CJK 一律丢弃：实测「能不能给别的公司做担保」里 `给/做/不/能` 这些单字
    会把 BM25 分数灌满，把"股份发行"顶到第一位——那不是检索，是噪声。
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
