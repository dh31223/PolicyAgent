import pytest

from policy_agent.retrieve.milvus_store import MilvusStore, build_expr
from policy_agent.retrieve.types import Filters


class FakeEmbedder:
    def __init__(self, dim: int = 8):
        self.dim = dim

    def encode(self, texts):
        return [[0.1] * self.dim for _ in texts]


def _chunk(cid: str = "c1", **meta) -> dict:
    m = {
        "company": "甲公司", "doc_type": "charter", "version": "2025-01",
        "label": "第一条", "clause_id": cid.split("#")[0], "clause_no": 1,
        "chapter_no": None, "page": None, "is_split": False, "ref_only": False,
        "announce_date": "2025-01-01", "raw_text": "正文内容",
    }
    m.update(meta)
    return {"chunk_id": cid, "content": "前缀\n第一条 正文内容", "metadata": m}


def _store(tmp_path, dim: int = 8) -> MilvusStore:
    return MilvusStore(uri=str(tmp_path / "t.db"), collection="t",
                       embedder=FakeEmbedder(dim), dim=dim)


def test_add_and_count(tmp_path):
    store = _store(tmp_path)
    assert store.add([_chunk("a"), _chunk("b")]) == 2
    assert store.count() == 2


def test_none_ints_become_zero_and_raw_text_gets_label(tmp_path):
    store = _store(tmp_path)
    store.add([_chunk()])
    row = store.client.query("t", filter="", output_fields=[
        "chapter_no", "page", "raw_text", "content"])[0]
    # INT64 字段不接受 None，_to_row 里兜成 0
    assert row["chapter_no"] == 0 and row["page"] == 0
    # BM25 输入要带条号，但不带上下文前缀
    assert row["raw_text"].startswith("第一条")
    assert row["content"].startswith("前缀")


def test_duplicate_chunk_id_overwrites(tmp_path):
    store = _store(tmp_path)
    store.add([_chunk()])
    store.add([_chunk()])
    assert store.count() == 1          # Lite 上同主键覆盖，不会变成 2


def test_rebuild_clears_previous(tmp_path):
    store = _store(tmp_path)
    store.add([_chunk("a"), _chunk("b")])
    assert store.count() == 2
    store.add([_chunk("c")], rebuild=True)
    assert store.count() == 1


def test_dim_mismatch_raises_before_insert(tmp_path):
    store = _store(tmp_path)
    store.embedder = FakeEmbedder(dim=16)     # 假装换了模型
    with pytest.raises(ValueError, match="维度"):
        store.add([_chunk()])


def test_empty_input(tmp_path):
    assert _store(tmp_path).add([]) == 0


# ---------------- 过滤表达式 ----------------

def test_build_expr_empty_when_no_condition():
    # 关键：没有条件时返回空串。写成 company == * 会去匹配字面量星号 → 0 条
    assert build_expr(None) == ""
    assert build_expr(Filters()) == ""


def test_build_expr_quotes_string_values():
    assert build_expr(Filters(company="宝色股份")) == 'company == "宝色股份"'


def test_build_expr_escapes_quotes():
    assert build_expr(Filters(company='a"b')) == 'company == "a\\"b"'


def test_build_expr_int_is_not_quoted():
    assert build_expr(Filters(clause_no=37)) == "clause_no == 37"


def test_build_expr_as_of_uses_comparison_not_equality():
    assert build_expr(Filters(as_of="2024-06")) == 'version <= "2024-06"'


def test_build_expr_combines_with_and():
    expr = build_expr(Filters(company="甲公司", doc_type="charter"))
    assert expr == 'company == "甲公司" and doc_type == "charter"'


# ---------------- 检索 ----------------

def test_search_returns_ranked_hits(tmp_path):
    store = _store(tmp_path)
    store.add([_chunk("a"), _chunk("b"), _chunk("c")])
    hits = store.search([0.1] * 8, top_k=2)
    assert len(hits) == 2
    assert [h.rank for h in hits] == [1, 2]
    assert all(h.source == "dense" for h in hits)


def test_search_filter_is_pushed_down(tmp_path):
    store = _store(tmp_path)
    store.add([_chunk("a", company="甲公司"), _chunk("b", company="乙公司")])
    hits = store.search([0.1] * 8, top_k=5, flt=Filters(company="乙公司"))
    assert [h.chunk_id for h in hits] == ["b"]
