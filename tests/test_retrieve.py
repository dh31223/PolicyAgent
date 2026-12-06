from policy_agent.retrieve.exact import ExactIndex
from policy_agent.retrieve.fuse import rrf
from policy_agent.retrieve.search import HybridRetriever
from policy_agent.retrieve.types import Filters, Hit


def _chunk(cid: str, clause_no: int, text: str, **kw) -> dict:
    meta = {
        "company": "甲公司", "code": "000001", "doc_type": "charter",
        "doc_type_label": "公司章程", "version": "2024-01",
        "label": f"第{clause_no}条", "clause_no": clause_no, "chapter_no": 1,
        "part": 1, "raw_text": text, "clause_id": cid.split("#")[0],
        "is_split": "#" in cid,
    }
    meta.update(kw)
    return {"chunk_id": cid, "content": text, "metadata": meta}


CHUNKS = [
    _chunk("A:C1", 1, "公司对外提供担保，应当经董事会审议通过。"),
    _chunk("A:C2", 2, "公司股份的发行实行公平、公正的原则。"),
    _chunk("A:C3", 3, "股东会由全体股东组成，是公司的权力机构。"),
    _chunk("B:C1", 1, "本制度所称关联交易是指公司与关联人之间发生的交易。",
           company="乙公司", doc_type="related_party"),
]


def test_exact_parses_clause_number():
    assert ExactIndex.parse_query("第三十七条怎么规定的") == (37, None)
    assert ExactIndex.parse_query("第4章讲什么") == (None, 4)


def test_exact_hits_only_that_clause():
    idx = ExactIndex(CHUNKS)
    hits = idx.search("第三条", top_k=5)
    assert [h.chunk_id for h in hits] == ["A:C3"]
    assert hits[0].source == "exact"


def test_exact_respects_company_filter():
    idx = ExactIndex(CHUNKS)
    hits = idx.search("第一条", top_k=5, flt=Filters(company="乙公司"))
    assert [h.chunk_id for h in hits] == ["B:C1"]


def test_bm25_puts_guarantee_first():
    r = HybridRetriever(CHUNKS)
    result = r.search("能不能给别的公司做担保", top_k=3)
    assert result.hits[0].chunk_id == "A:C1"


def test_rrf_prefers_doc_found_by_multiple_channels():
    ch = {
        "exact": [Hit("X", 1.0, "exact", 1), Hit("Y", 1.0, "exact", 2)],
        "bm25": [Hit("Y", 9.0, "bm25", 1)],
    }
    fused = rrf(ch, k=60)
    assert fused[0].chunk_id == "Y"        # 两路都命中，排名靠前
    assert fused[0].source == "rrf:exact"


class FakeStore:
    """模拟 Milvus：只命中一条稠密结果。"""
    def __init__(self, hits): self._hits = hits
    def add(self, chunks): pass
    def count(self): return len(self._hits)
    def search(self, vector, top_k, flt=None):
        return self._hits[:top_k]


def test_三路合并():
    store = FakeStore([Hit("A:C2", 0.9, "dense", 1)])
    r = HybridRetriever(CHUNKS, store=store, embedder=lambda q: [0.1, 0.2])
    result = r.search("股份发行", top_k=5)
    assert "dense" in result.per_channel
    assert "A:C2" in [h.chunk_id for h in result.hits]


def test_dense_failure_does_not_break_search():
    class Broken:
        def add(self, chunks): pass
        def count(self): return 0
        def search(self, *a, **k): raise RuntimeError("milvus down")

    r = HybridRetriever(CHUNKS, store=Broken(), embedder=lambda q: [0.0])
    result = r.search("担保", top_k=3)
    assert result.hits                       # 稠密挂了，其它通道照常出结果
    assert "dense" not in result.per_channel


def test_reranker_can_reorder():
    def reranker(query, candidates, top_k):
        # 故意把最后一名提到第一，验证重排确实生效
        return [c[0] for c in reversed(candidates)][:top_k]

    # 用能召回多条候选的查询，否则"反转"没有可反转的东西
    r = HybridRetriever(CHUNKS, reranker=reranker)
    plain = HybridRetriever(CHUNKS).search("公司", top_k=2).hits[0].chunk_id
    reranked = r.search("公司", top_k=2).hits[0].chunk_id
    assert plain != reranked


def test_full_text_rebuilds_split_clause():
    chunks = [
        _chunk("A:C9#p1", 9, "前半段", label="第九条", is_split=True, part=1,
               clause_id="A:C9"),
        _chunk("A:C9#p2", 9, "后半段", label="第九条", is_split=True, part=2,
               clause_id="A:C9"),
    ]
    r = HybridRetriever(chunks)
    assert r.full_text("A:C9#p1") == "前半段后半段"


def test_as_of_filter_keeps_old_version_only():
    chunks = [
        _chunk("V1:C1", 1, "旧版担保规定。", version="2023-01"),
        _chunk("V2:C1", 1, "新版担保规定。", version="2025-01"),
    ]
    r = HybridRetriever(chunks)
    result = r.search("担保规定", flt=Filters(as_of="2024-01"), top_k=5)
    assert [h.chunk_id for h in result.hits] == ["V1:C1"]
