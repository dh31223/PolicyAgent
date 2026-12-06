"""工作流节点：解析问题 → 生成答案 → 校验引用 → 修补/拒答。

每个节点只做一件事，读写 state 的固定字段。真正的循环在 graph.agent_node 里。
"""

from __future__ import annotations

import os
import re

from policy_agent.agent.prompts import (
    GENERATE_SYSTEM,
    REFUSE_TEMPLATE,
    VERIFY_SYSTEM,
)
from policy_agent.agent.state import (
    AgentState,
    citations_from_eids,
    evidence_context,
)
from policy_agent.agent.tools import get_retriever
from policy_agent.ingest.parse import cn2int
from policy_agent.models import get_llm
from policy_agent.retrieve.types import Filters

# 只有"明确的文件类型短语"才下过滤，否则会把问题限制死。
# 比如问"章程里对外担保怎么规定"，不应该只查章程——担保规定多半在担保制度里。
DOC_TYPE_PHRASES: dict[str, str] = {
    "公司章程": "charter",
    "章程": "charter",
    "股东大会议事规则": "shareholders_rules",
    "股东会议事规则": "shareholders_rules",
    "董事会议事规则": "board_rules",
    "监事会议事规则": "supervisor_rules",
    "独立董事工作制度": "independent_director",
    "独立董事制度": "independent_director",
    "关联交易管理制度": "related_party",
    "关联交易决策制度": "related_party",
    "对外担保管理制度": "external_guarantee",
    "对外担保决策制度": "external_guarantee",
    "募集资金管理制度": "raised_funds",
    "募集资金管理办法": "raised_funds",
    "信息披露管理制度": "information_disclosure",
    "信息披露事务管理制度": "information_disclosure",
    "内幕信息知情人": "insider",
}

USE_LLM_JUDGE = os.getenv("AGENT_VERIFY_JUDGE", "1") == "1"


# ---------------------------------------------------------------- 1. 解析

def parse_question(question: str, companies: set[str]) -> Filters:
    """纯函数版本：给定问句和已知公司集合，抽出过滤条件。

    抽不出来就留空——宁可多召回，也不要因为过滤错而漏掉。
    比如问"章程里对外担保怎么规定"，doc_type 会保持 None：
    担保规定多半写在《对外担保管理制度》里，不在章程里。
    """
    company = next((c for c in companies if c in question), None)

    matched = {key for phrase, key in DOC_TYPE_PHRASES.items() if phrase in question}
    doc_type = next(iter(matched)) if len(matched) == 1 else None

    as_of = None
    m = re.search(r"(20\d{2})\s*年", question)
    if m:
        as_of = f"{m.group(1)}-12"
    else:
        m = re.search(r"(20\d{2})[-/](\d{1,2})", question)
        if m:
            as_of = f"{m.group(1)}-{int(m.group(2)):02d}"

    clause_no = None
    m = re.search(r"第\s*([〇零一二三四五六七八九十百千\d]+)\s*条", question)
    if m:
        clause_no = cn2int(m.group(1)) or None

    return Filters(company=company, doc_type=doc_type, as_of=as_of, clause_no=clause_no)


def parse_query(state: AgentState) -> dict:
    """从问句里抽过滤条件。公司名单从语料里取。"""
    companies = {c["metadata"]["company"] for c in get_retriever().chunks}
    filters = parse_question(state["question"], companies)
    trace = (f"parse: company={filters.company} doc_type={filters.doc_type} "
             f"as_of={filters.as_of} clause={filters.clause_no}")
    return {"filters": filters, "trace": state.get("trace", []) + [trace]}


# ---------------------------------------------------------------- 2. 生成

def generate(state: AgentState) -> dict:
    llm = get_llm()
    context = evidence_context(state)
    issues = (state.get("verify") or {}).get("issues") or []

    prompt = f"问题：{state['question']}\n\n【证据】\n{context}\n"

    previous_answer = state.get("prev_answer") or ""
    if issues:
        prompt += "\n上一轮校验未通过，问题如下：\n- " + "\n- ".join(issues) + "\n"
        if previous_answer:
            # 关键：基于上一版改，不要从零重写。
            # 实测让模型"重写"时它会直接放弃（1000 字变 12 字），
            # 而给一版草稿让它改，它只会删掉没依据的句子。
            prompt += ("\n上一版答案（请保留其中有依据的部分，只修改被指出的问题）：\n"
                       f"{previous_answer}\n")

    try:
        data = llm.json(prompt, system=GENERATE_SYSTEM)
    except Exception:  # noqa: BLE001 - 模型没吐合法 JSON 时退化成纯文本
        data = {"answer": llm.complete(prompt, system=GENERATE_SYSTEM),
                "citations": [], "confidence": "low"}

    answer = str(data.get("answer") or "").strip()
    citations = citations_from_eids(state, data.get("citations") or [])
    trace = f"generate: {len(answer)} 字, {len(citations)} 条引用"
    return {"answer": answer, "citations": citations,
            "trace": state.get("trace", []) + [trace]}


# ---------------------------------------------------------------- 3. 校验

def verify(state: AgentState) -> dict:
    """规则校验 + 可选的 LLM 审核。

    注意：节点函数只能有一个参数。LangGraph 会把 config 作为第二个位置参数传进来，
    写个 `llm=None` 形参会被 config 顶掉，审核就静默失效了。

    规则部分能挡住三类硬错误：没引用、引用不存在、引用没写进正文。
    LLM 审核部分判断"引用是否真的支撑结论"——这是规则做不到的。
    """
    issues: list[str] = []
    answer = state.get("answer") or ""
    citations = state.get("citations") or []
    by_eid = {ev.eid: ev for ev in state["evidence"].values()}

    if not answer:
        issues.append("答案为空")
    if not citations:
        issues.append("没有给出任何引用")

    unknown = [c.eid for c in citations if c.eid not in by_eid]
    if unknown:
        issues.append(f"引用了不存在的证据编号：{unknown}")

    missing_marker = [c.eid for c in citations if f"[{c.eid}]" not in answer]
    if missing_marker:
        issues.append(f"答案正文里没有出现这些引用标记：{missing_marker}")

    if USE_LLM_JUDGE and not issues and citations:
        judge = _judge(state)
        if judge and not judge.get("supported", True):
            issues.extend(judge.get("issues") or ["引用未获审核通过"])

    previous = (state.get("verify") or {}).get("retries", 0)
    passed = not issues
    trace = f"verify: {'通过' if passed else f'{len(issues)} 个问题'}"
    return {
        "verify": {"passed": passed, "issues": issues, "retries": previous},
        "status": "answered" if passed else state.get("status", "running"),
        "trace": state.get("trace", []) + [trace],
    }


def _judge(state: AgentState) -> dict | None:
    try:
        llm = get_llm()
        parts = [f"问题：{state['question']}", f"答案：{state['answer']}", "引用条款："]
        by_eid = {ev.eid: ev for ev in state["evidence"].values()}
        for c in state.get("citations") or []:
            ev = by_eid.get(c.eid)
            if ev:
                # 审核要看全文：拿截断版去审，会把"引文里没有"的假问题报出来
                parts.append(f"[{c.eid}] {ev.company}《{ev.doc_type_label}》{ev.label}\n{ev.text[:2000]}")
        return llm.json("\n\n".join(parts), system=VERIFY_SYSTEM)
    except Exception:  # noqa: BLE001 - 审核失败不该阻断主流程
        return None


# ---------------------------------------------------------------- 4. 修补 / 拒答

def repair(state: AgentState) -> dict:
    retries = (state.get("verify") or {}).get("retries", 0) + 1
    verify_info = {**(state.get("verify") or {}), "retries": retries, "passed": False}
    return {"verify": verify_info,
            "prev_answer": state.get("answer") or "",   # 留给 generate 做局部修改
            "trace": state.get("trace", []) + [f"repair: 第 {retries} 次重写"]}


def refuse(state: AgentState) -> dict:
    issues = (state.get("verify") or {}).get("issues") or []
    if not state["evidence"]:
        reason = "没有检索到相关条款"
    else:
        reason = "；".join(issues) or "现有证据不足以支撑结论"
    answer = REFUSE_TEMPLATE.format(reason=reason)
    return {"answer": answer, "citations": [], "status": "refused",
            "trace": state.get("trace", []) + ["refuse: 拒答"]}


def warn(state: AgentState) -> dict:
    """修补后仍未完全通过校验，但如果已有引用，就带警告返回。

    直接拒答一个 1400 字、12 条引用的答案太浪费——用户更需要"结论 + 哪几处没核准"，
    而不是"不知道"。真正一个字都拿不出来时才走 refuse。
    """
    issues = (state.get("verify") or {}).get("issues") or []
    note = "\n\n---\n⚠️ 以上结论未完全通过引用校验，请自行核对：\n" + \
           "\n".join(f"- {i}" for i in issues)
    return {"answer": (state.get("answer") or "") + note,
            "status": "answered_with_warnings",
            "trace": state.get("trace", []) + [f"warn: 带 {len(issues)} 条警告返回"]}
