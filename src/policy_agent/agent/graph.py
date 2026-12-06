"""LangGraph 工作流：解析 → 检索循环 → 生成 → 校验 → 修补/拒答。

分工：
    外层工作流（本文件）  —— 步骤之间怎么跳，可断点、可流式、可追踪
    内层 ReAct 循环（agent_node）—— 一步之内怎么想，手写，预算可控

不用 create_react_agent 的原因：它把工具选择、停止条件、消息裁剪全封装了，
而这三件事恰好是"预算控制 / 证据池 / 引用编号"要插手的地方。
"""

from __future__ import annotations

import json
from typing import Any

from langgraph.graph import END, START, StateGraph

from policy_agent.agent.nodes import (
    generate,
    parse_query,
    refuse,
    repair,
    verify,
    warn,
)
from policy_agent.agent.state import AgentState
from policy_agent.agent.tools import TOOL_SCHEMAS, dispatch, get_retriever
from policy_agent.models import get_llm

_AGENT_SYSTEM = """你是企业制度检索助手，通过调用工具从知识库里找依据。

工作方式：
1. 先调用 search_docs 检索。查询词要具体（"对外担保的审批权限"比"担保"好）。
2. 命中切题但被截断时，用 open_clause 打开全文。
3. 每轮后判断：证据够了吗？不够就换关键词、调整过滤条件再查；够了就停止调用工具。
4. 不要重复完全相同的查询。

你不负责写答案，只负责找证据。不要编造条款内容。"""


def _assistant_message(msg: Any) -> dict:
    """把 SDK 返回的 message 转成可回传的 dict（保留 tool_calls）。"""
    tool_calls = []
    for call in getattr(msg, "tool_calls", None) or []:
        tool_calls.append({
            "id": call.id,
            "type": "function",
            "function": {
                "name": call.function.name,
                "arguments": call.function.arguments or "{}",
            },
        })
    return {"role": "assistant", "content": msg.content or "", "tool_calls": tool_calls}


def agent_node(state: AgentState) -> dict:
    """手写的 ReAct 循环：调工具直到模型说够了，或预算耗尽。"""
    llm = get_llm()
    filters = state.get("filters")
    messages: list[dict] = [
        {"role": "system", "content": _AGENT_SYSTEM},
        {"role": "user", "content": (
            f"问题：{state['question']}\n"
            f"可用过滤条件：公司={getattr(filters, 'company', None)}，"
            f"文件类型={getattr(filters, 'doc_type', None)}，"
            f"时间上限={getattr(filters, 'as_of', None)}\n"
            "请开始检索。")},
    ]
    trace = list(state.get("trace") or [])

    while state["steps"] < state["max_steps"]:
        msg = llm.chat(messages, tools=TOOL_SCHEMAS)
        calls = getattr(msg, "tool_calls", None) or []

        if not calls:
            trace.append("agent: 模型判断证据已够，停止检索")
            break

        messages.append(_assistant_message(msg))
        for call in calls:
            if state["tool_calls"] >= state["max_tool_calls"]:
                trace.append("agent: 工具调用达到上限")
                break
            state["tool_calls"] += 1
            name = call.function.name
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            result = dispatch(state, name, args)
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result, ensure_ascii=False),
            })
            target = args.get("query") or args.get("eid") or args.get("company") or ""
            # 不要用 result.get("count", "err") 判断成败——open_clause 返回的是 eid 不是 count
            if result.get("ok"):
                detail = result.get("count", result.get("eid", "ok"))
            else:
                detail = f"失败: {str(result.get('error'))[:40]}"
            trace.append(f"agent: {name}({target}) → {detail}")

        state["steps"] += 1
        if state["tool_calls"] >= state["max_tool_calls"]:
            break

    trace.append(f"agent: 证据 {len(state['evidence'])} 条，"
                 f"步数 {state['steps']}，工具 {state['tool_calls']}")
    return {
        "steps": state["steps"],
        "tool_calls": state["tool_calls"],
        "evidence": state["evidence"],
        "search_log": state["search_log"],
        "trace": trace,
    }


# ---------------------------------------------------------------- 路由

def route_after_agent(state: AgentState) -> str:
    # 什么都没查到就别硬编，直接拒答
    return "generate" if state.get("evidence") else "refuse"


def route_after_verify(state: AgentState) -> str:
    info = state.get("verify") or {}
    if info.get("passed"):
        return "end"
    if info.get("retries", 0) < 1:      # 只允许修补一次，避免无限循环
        return "repair"
    # 修补后仍不合格：有引用就带警告返回，一个字都拿不出来才拒答
    return "warn" if state.get("citations") else "refuse"


# ---------------------------------------------------------------- 组图

def build_graph(checkpointer: Any | None = None):
    builder = StateGraph(AgentState)

    builder.add_node("parse_query", parse_query)
    builder.add_node("agent", agent_node)
    builder.add_node("generate", generate)
    builder.add_node("verify", verify)
    builder.add_node("repair", repair)
    builder.add_node("refuse", refuse)
    builder.add_node("warn", warn)

    builder.add_edge(START, "parse_query")
    builder.add_edge("parse_query", "agent")
    builder.add_conditional_edges("agent", route_after_agent,
                                  {"generate": "generate", "refuse": "refuse"})
    builder.add_edge("generate", "verify")
    builder.add_conditional_edges("verify", route_after_verify,
                                  {"end": END, "repair": "repair",
                                   "warn": "warn", "refuse": "refuse"})
    builder.add_edge("repair", "generate")
    builder.add_edge("refuse", END)
    builder.add_edge("warn", END)

    return builder.compile(checkpointer=checkpointer)


def warmup() -> None:
    """预热检索器（加载语料 + Milvus），避免第一次提问卡十几秒。"""
    get_retriever()
