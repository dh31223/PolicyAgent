import pytest

from policy_agent.agent import nodes
from policy_agent.agent.graph import route_after_agent, route_after_verify
from policy_agent.agent.state import (
    add_evidence, citations_from_eids, evidence_context, new_state,
)


def _state_with_evidence(n: int = 2):
    state = new_state("测试问题")
    for i in range(1, n + 1):
        add_evidence(
            state, clause_id=f"c{i}", text=f"第{i}条正文内容，长度足够用于测试。",
            company="甲公司", doc_type_label="公司章程", version="2025-01",
            label=f"第{i}条", clause_no=i, pages=[i], rects=[], score=0.9,
        )
    return state


# ---------------- state ----------------

def test_new_state_defaults():
    s = new_state("问题")
    assert s["status"] == "running"
    assert s["evidence"] == {}
    assert s["steps"] == 0 and s["tool_calls"] == 0


def test_evidence_gets_sequential_ids():
    s = _state_with_evidence(3)
    assert [ev.eid for ev in s["evidence"].values()] == ["E1", "E2", "E3"]


def test_evidence_deduped_by_clause_id():
    s = _state_with_evidence(1)
    again = add_evidence(
        s, clause_id="c1", text="重复", company="甲", doc_type_label="章程",
        version="2025-01", label="第一条", clause_no=1, score=0.99)
    assert len(s["evidence"]) == 1
    assert again.eid == "E1"
    assert again.score == 0.99          # 分数取较大值


def test_evidence_context_contains_ids_and_text():
    ctx = evidence_context(_state_with_evidence(2))
    assert "[E1]" in ctx and "[E2]" in ctx
    assert "第四条正文" not in ctx
    assert "第1条正文" in ctx


def test_citations_drop_unknown_eids():
    s = _state_with_evidence(2)
    cits = citations_from_eids(s, ["E1", "E9"])
    assert [c.eid for c in cits] == ["E1"]


# ---------------- 问题解析 ----------------

def test_parse_company_and_clause():
    f = nodes.parse_question("宝色股份第三十七条怎么规定的", {"宝色股份", "竞业达"})
    assert f.company == "宝色股份"
    assert f.clause_no == 37


def test_parse_as_of_year():
    f = nodes.parse_question("2023年时对外担保的审批权限", {"甲公司"})
    assert f.as_of == "2023-12"


def test_parse_doc_type_only_when_unambiguous():
    # 只提到一种制度：放心过滤
    f = nodes.parse_question("对外担保管理制度里怎么规定的", {"甲公司"})
    assert f.doc_type == "external_guarantee"

    # 用户明确说了"章程里"，就该限定到章程
    f2 = nodes.parse_question("章程里对外担保怎么规定", {"甲公司"})
    assert f2.doc_type == "charter"

    # 同时提到两种类型 → 不下过滤，否则会漏掉另一半
    f3 = nodes.parse_question("章程和对外担保管理制度有什么区别", {"甲公司"})
    assert f3.doc_type is None


# ---------------- 校验 ----------------

def test_verify_passes_with_marker(monkeypatch):
    monkeypatch.setattr(nodes, "USE_LLM_JUDGE", False)
    s = _state_with_evidence(2)
    s["answer"] = "对外担保须经董事会审议 [E1]。"
    s["citations"] = citations_from_eids(s, ["E1"])
    out = nodes.verify(s)["verify"]
    assert out["passed"] is True and out["issues"] == []


def test_verify_flags_missing_citation(monkeypatch):
    monkeypatch.setattr(nodes, "USE_LLM_JUDGE", False)
    s = _state_with_evidence(1)
    s["answer"] = "对外担保须经董事会审议。"
    s["citations"] = []
    out = nodes.verify(s)["verify"]
    assert out["passed"] is False
    assert any("引用" in i for i in out["issues"])


def test_verify_flags_marker_missing_from_text(monkeypatch):
    monkeypatch.setattr(nodes, "USE_LLM_JUDGE", False)
    s = _state_with_evidence(1)
    s["answer"] = "对外担保须经董事会审议。"      # 有引用对象但正文没标
    s["citations"] = citations_from_eids(s, ["E1"])
    out = nodes.verify(s)["verify"]
    assert out["passed"] is False
    assert any("标记" in i for i in out["issues"])


def test_repair_increments_retries():
    s = _state_with_evidence(1)
    s["verify"] = {"passed": False, "issues": ["x"], "retries": 0}
    assert nodes.repair(s)["verify"]["retries"] == 1


def test_refuse_explains_reason():
    s = new_state("问题")
    out = nodes.refuse(s)
    assert out["status"] == "refused"
    assert "无法回答" in out["answer"]


# ---------------- 路由 ----------------

def test_route_after_agent():
    empty = new_state("q")
    assert route_after_agent(empty) == "refuse"
    assert route_after_agent(_state_with_evidence(1)) == "generate"


def test_route_after_verify():
    assert route_after_verify({"verify": {"passed": True}}) == "end"
    assert route_after_verify({"verify": {"passed": False, "retries": 0}}) == "repair"
    # 修补后仍不合格：有引用就带警告返回，没引用才拒答
    assert route_after_verify(
        {"verify": {"passed": False, "retries": 1}, "citations": [object()]}) == "warn"
    assert route_after_verify(
        {"verify": {"passed": False, "retries": 1}, "citations": []}) == "refuse"


def test_warn_keeps_answer_and_lists_issues():
    s = _state_with_evidence(1)
    s["answer"] = "对外担保须经董事会审议 [E1]。"
    s["verify"] = {"issues": ["引用 E1 不足以支撑"], "retries": 1}
    out = nodes.warn(s)
    assert out["status"] == "answered_with_warnings"
    assert "对外担保须经董事会审议" in out["answer"]
    assert "不足以支撑" in out["answer"]
