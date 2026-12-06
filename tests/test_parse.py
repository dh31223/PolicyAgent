from policy_agent.index.documents import (
    MAX_CHARS,
    build_documents,
    split_long,
    validate,
)
from policy_agent.ingest.parse import cn2int, normalize_markers


# ---------------- 解析层的纯函数 ----------------

def test_cn2int_basic():
    assert cn2int("一") == 1
    assert cn2int("十") == 10
    assert cn2int("三十") == 30
    assert cn2int("一百一十三") == 113
    assert cn2int("二百零五") == 205


def test_cn2int_digits_and_garbage():
    assert cn2int("37") == 37
    assert cn2int("甲") == 0


def test_normalize_spaced_marker():
    # 加粗排版会把数字拆开，实测出现在晓鸣股份《募集资金管理制度》
    assert normalize_markers("第 三十 条 公司董事会") == "第三十条 公司董事会"
    assert normalize_markers("第 一 章 总则") == "第一章 总则"
    assert normalize_markers("第一条 公司依照") == "第一条 公司依照"


# ---------------- 切割层 ----------------

def _tree(text: str) -> dict:
    return {
        "meta": {"company": "甲公司", "code": "000001", "doc_type": "charter",
                 "doc_type_label": "公司章程", "version": "2024-01",
                 "announce_date": "2024-01-01", "source_pdf": "x.pdf"},
        "chapters": [{"no": 1, "label": "第一章", "title": "总则"}],
        "sections": [],
        "clauses": [{
            "node_id": "C1", "no": 1, "label": "第一条", "chapter": 1,
            "section": None, "text": text, "pages": [1],
            "rects": [{"page": 1, "bbox": [0, 0, 1, 1]}], "items": [],
        }],
    }


def test_short_clause_is_ref_only_and_gets_prefix():
    docs = build_documents(_tree("见第三条"))
    assert len(docs) == 1
    assert docs[0].metadata["ref_only"] is True
    # 没有上下文前缀的话，向量空间里分不出这是哪份文件的第几条
    assert docs[0].page_content.startswith("甲公司《公司章程》（2024-01）第一章 总则")


def test_long_clause_splits_with_unique_ids():
    docs = build_documents(_tree("（一）" + "甲" * 600 + "（二）" + "乙" * 600))
    assert len(docs) == 2
    ids = [d.metadata["chunk_id"] for d in docs]
    assert len(ids) == len(set(ids))          # 主键唯一，进索引不会互相覆盖
    assert ids[1].endswith("#p2")
    assert all(d.metadata["parent_id"] == ids[0].split("#")[0] for d in docs)


def test_single_huge_item_is_force_split():
    # 没有项、没有句号的一段 2000 字，装箱救不了，必须硬切
    docs = build_documents(_tree("甲" * 2000))
    assert len(docs) >= 3
    assert max(len(d.metadata["raw_text"]) for d in docs) <= MAX_CHARS


def test_split_long_keeps_all_text():
    text = "（一）" + "甲" * 600 + "（二）" + "乙" * 600
    assert "".join(split_long(text)).replace(" ", "") == text


def test_validate_passes_on_clean_input():
    tree = _tree("这是一条用于校验的正文，长度足够触发正常路径。")
    assert validate(tree, build_documents(tree)) == []


def test_validate_catches_lost_text():
    tree = _tree("这是一条用于校验的正文，长度足够触发正常路径。")
    docs = build_documents(tree)
    docs[0].metadata["raw_text"] = "被篡改"
    assert any("不一致" in i for i in validate(tree, docs))
