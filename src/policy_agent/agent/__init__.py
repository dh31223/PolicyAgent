"""Agent 层：手写循环与工具集。"""
from dataclasses import dataclass

from langgraph.graph import MessagesState, StateGraph

from policy_agent.retrieve.types import Filters


@dataclass
class Evidence:
    eid: str                 # E1 / E2，引用锚点
    clause_id: str
    text: str                # 完整条款正文（不含前缀）
    company: str
    doc_type_label: str
    version: str
    label: str               # 第X条
    clause_no: int
    pages: list[int]
    rects: list[dict]        # 前端定位高亮用
    score: float





@dataclass
class Citation:
    eid: str
    clause_id: str
    label: str
    company: str
    doc_type_label: str
    version: str
    page: int




class AgentState(MessagesState):
    # ---- 输入 ----
    question: str
    filters: Filters  # 从问句抽出的检索约束

    # ---- 过程 ----
    evidence: dict[str, Evidence]  # clause_id → 证据，跨轮累积、去重
    search_log: list[dict]  # 每次检索的 (query, filters, 命中数)，用于去重
    steps: int  # agent 循环已走步数
    tool_calls: int  # 工具调用总数（预算）

    # ---- 输出 ----
    answer: str
    citations: list[Citation]
    verify: dict  # {"passed": bool, "issues": [...], "retries": int}
    status: str  # running | answered | refused | failed



def parse_query(state: AgentState) -> AgentState:
    pass


def agent(state: AgentState) -> AgentState:
    pass


def generate(state: AgentState) -> AgentState:
    pass


def verify(state: AgentState) -> AgentState:
    pass


def repair(state: AgentState) -> AgentState:
    pass


def refuse(state: AgentState) -> AgentState:
    pass


def create_graph():
    builder = StateGraph(AgentState)

    builder.add_node("parse_query", parse_query)
    builder.add_node("agent", agent)  # ← 你手写的循环塞在这里
    builder.add_node("generate", generate)
    builder.add_node("verify", verify)
    builder.add_node("repair", repair)
    builder.add_node("refuse", refuse)




