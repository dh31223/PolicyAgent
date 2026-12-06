"""Agent 的状态与证据模型。

核心区分：
    evidence   = 我查到过什么（跨轮累积、按 clause_id 去重）
    citations  = 我实际用了什么（只能从 evidence 里挑）

这个区分是"引用可校验"的前提：LLM 只能引用证据池里的编号 [E1]，
verify 节点拿编号回查原文，才能程序化判断"这句话有没有依据"，
而不是让模型自己声称"我引用了"。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypedDict

from policy_agent.retrieve.types import Filters

MAX_PER_EVIDENCE_CHARS = 1500    # 单条证据塞进 prompt 的上限（中位条款只有 99 字，1500 足够覆盖绝大多数）
DEFAULT_MAX_STEPS = 6
DEFAULT_MAX_TOOL_CALLS = 10


@dataclass
class Evidence:
    eid: str                  # E1 / E2，给模型看的引用锚点
    clause_id: str
    text: str                 # 完整条款正文
    company: str
    doc_type_label: str
    version: str
    label: str                # 第X条
    clause_no: int
    pages: list[int] = field(default_factory=list)
    rects: list[dict] = field(default_factory=list)
    score: float = 0.0

    def head(self) -> str:
        page = self.pages[0] if self.pages else "?"
        return (f"[{self.eid}] {self.company}《{self.doc_type_label}》"
                f"（{self.version}）{self.label}（第 {page} 页）")

    def render(self, max_chars: int = MAX_PER_EVIDENCE_CHARS) -> str:
        if len(self.text) <= max_chars:
            return f"{self.head()}\n{self.text}"
        # 必须显式标注"已截断"，否则模型会引用被切掉的内容，
        # 校验时就会报"引文里没有这句话"——这个坑真踩过。
        return (f"{self.head()}\n{self.text[:max_chars]}\n"
                f"……（本条较长，以上为前 {max_chars} 字，完整内容请用 open_clause 打开）")


@dataclass
class Citation:
    eid: str
    clause_id: str
    label: str
    company: str
    doc_type_label: str
    version: str
    page: int | None = None


class AgentState(TypedDict, total=False):
    # 输入
    question: str
    filters: Filters

    # 过程
    evidence: dict[str, Evidence]     # clause_id → Evidence
    search_log: list[dict]
    steps: int
    tool_calls: int
    max_steps: int
    max_tool_calls: int
    trace: list[str]

    # 输出
    answer: str
    citations: list[Citation]
    verify: dict
    prev_answer: str                  # 上一版答案，供 repair 做局部修改
    status: str                       # running | answered | refused | failed


def new_state(question: str, max_steps: int = DEFAULT_MAX_STEPS,
              max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS) -> AgentState:
    return AgentState(
        question=question,
        filters=Filters(),
        evidence={},
        search_log=[],
        steps=0,
        tool_calls=0,
        max_steps=max_steps,
        max_tool_calls=max_tool_calls,
        trace=[],
        answer="",
        citations=[],
        verify={},
        status="running",
    )


def add_evidence(state: AgentState, *, clause_id: str, text: str, company: str,
                 doc_type_label: str, version: str, label: str, clause_no: int,
                 pages: list[int] | None = None, rects: list[dict] | None = None,
                 score: float = 0.0) -> Evidence:
    """加入证据池。同一个条款被多次检索到只保留一条，分数取较大值。"""
    existing = state["evidence"].get(clause_id)
    if existing is not None:
        existing.score = max(existing.score, score)
        return existing

    ev = Evidence(
        eid=f"E{len(state['evidence']) + 1}",
        clause_id=clause_id, text=text, company=company,
        doc_type_label=doc_type_label, version=version,
        label=label, clause_no=clause_no,
        pages=pages or [], rects=rects or [], score=score,
    )
    state["evidence"][clause_id] = ev
    return ev


def evidence_context(state: AgentState) -> str:
    """证据池 → prompt 片段。没有证据时返回空串。"""
    if not state["evidence"]:
        return ""
    ordered = sorted(state["evidence"].values(), key=lambda e: e.eid)
    return "\n\n".join(ev.render() for ev in ordered)


def citations_from_eids(state: AgentState, eids: list[str]) -> list[Citation]:
    """把模型给的 [E1, E3] 映射成引用对象；未知编号直接丢弃（verify 会发现）。"""
    by_eid = {ev.eid: ev for ev in state["evidence"].values()}
    out: list[Citation] = []
    for eid in eids:
        ev = by_eid.get(str(eid).strip().strip("[]"))
        if ev is None:
            continue
        out.append(Citation(
            eid=ev.eid, clause_id=ev.clause_id, label=ev.label,
            company=ev.company, doc_type_label=ev.doc_type_label,
            version=ev.version, page=ev.pages[0] if ev.pages else None,
        ))
    return out
