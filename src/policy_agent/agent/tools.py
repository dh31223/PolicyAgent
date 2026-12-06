"""Agent 工具集：检索与取全文。

工具只负责取数，不做推理。命中结果写入 state 的证据池，
返回给模型的是压缩视图（编号、出处、摘要），避免上下文被全文撑爆。
"""

from __future__ import annotations

import logging
from typing import Any

from policy_agent.agent.state import AgentState, add_evidence
from policy_agent.config import PROJECT_ROOT
from policy_agent.models import get_embedder, get_reranker
from policy_agent.retrieve.search import HybridRetriever, load_chunks
from policy_agent.retrieve.types import Filters

logger = logging.getLogger(__name__)

_PREVIEW_CHARS = 90
_CACHE: dict[str, HybridRetriever] = {}


def get_retriever() -> HybridRetriever:
    """全局单例，初始化成本高（加载语料、建 BM25 索引、连 Milvus），只做一次。

    Milvus 不可用时（例如 ARM 环境缺少 milvus-lite 二进制）自动退化为
    exact + BM25 两路检索，服务仍可启动。
    """
    if "r" not in _CACHE:
        chunks = load_chunks(PROJECT_ROOT / "corpus" / "chunks.jsonl")
        from policy_agent.retrieve.milvus_store import MilvusStore

        try:
            store = MilvusStore()
            embedder = get_embedder().encode_query
        except Exception as exc:  # noqa: BLE001 - 缺依赖或索引缺失时降级
            logger.warning("Milvus 不可用，退化为 exact + BM25 检索：%s", exc)
            store, embedder = None, None

        _CACHE["r"] = HybridRetriever(
            chunks, store=store, embedder=embedder, reranker=get_reranker())
    return _CACHE["r"]


# ---------------------------------------------------------------- schema

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "在企业制度库中检索条款。返回命中的条款编号与摘要，"
                           "全文需要再用 open_clause 打开。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索词，要具体"},
                    "company": {"type": "string", "description": "限定的公司简称，可选"},
                    "doc_type": {
                        "type": "string",
                        "description": "限定的文件类型，可选：charter / shareholders_rules / "
                                       "board_rules / independent_director / related_party / "
                                       "external_guarantee / raised_funds / "
                                       "information_disclosure / insider",
                    },
                    "as_of": {
                        "type": "string",
                        "description": "只看该时间点之前生效的版本，格式 YYYY-MM，可选",
                    },
                    "top_k": {"type": "integer", "description": "返回条数，默认 5"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_clause",
            "description": "打开一条条款的完整原文。参数用证据编号（如 E3）或条款号（如 37）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "eid": {"type": "string", "description": "证据编号，如 E3"},
                    "clause_no": {"type": "integer", "description": "条款号，如 37"},
                    "company": {"type": "string", "description": "配合 clause_no 使用，可选"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": "列出知识库里有哪些制度文件（公司 + 文件类型 + 版本），"
                           "用于回答'你们有哪些制度'这类元问题。",
            "parameters": {
                "type": "object",
                "properties": {
                    "company": {"type": "string", "description": "限定公司，可选"},
                },
            },
        },
    },
]


# ---------------------------------------------------------------- 实现

def _merge_filters(state: AgentState, company: str | None = None,
                   doc_type: str | None = None, as_of: str | None = None) -> Filters:
    base = state.get("filters") or Filters()
    return Filters(
        company=company or base.company,
        doc_type=doc_type or base.doc_type,
        version=base.version,
        as_of=as_of or base.as_of,
    )


def search_docs(state: AgentState, query: str, company: str | None = None,
                doc_type: str | None = None, as_of: str | None = None,
                top_k: int = 5) -> dict[str, Any]:
    flt = _merge_filters(state, company, doc_type, as_of)
    result = get_retriever().search(query, flt=flt, top_k=top_k)

    rows: list[dict] = []
    for hit in result.hits:
        chunk = result.chunks[hit.chunk_id]
        meta = chunk["metadata"]
        evidence = add_evidence(
            state,
            clause_id=meta["clause_id"],
            text=result.full_text[hit.chunk_id],
            company=meta["company"],
            doc_type_label=meta["doc_type_label"],
            version=meta["version"],
            label=meta["label"],
            clause_no=meta["clause_no"],
            pages=meta["pages"],
            rects=meta["rects"],
            score=hit.score,
        )
        rows.append({
            "eid": evidence.eid,
            "company": meta["company"],
            "doc_type": meta["doc_type_label"],
            "version": meta["version"],
            "label": meta["label"],
            "page": meta["pages"][0] if meta["pages"] else None,
            "score": round(hit.score, 4),
            "preview": evidence.text[:_PREVIEW_CHARS],
        })

    state["search_log"].append({
        "query": query,
        "company": flt.company, "doc_type": flt.doc_type, "as_of": flt.as_of,
        "count": len(rows),
    })

    return {
        "ok": True,
        "count": len(rows),
        "results": rows,
        "hint": f"证据池已有 {len(state['evidence'])} 条。需要全文用 open_clause(eid)；"
                f"证据够了就停止调用工具。",
    }


def open_clause(state: AgentState, eid: str | None = None,
                clause_no: int | None = None, company: str | None = None) -> dict[str, Any]:
    if eid:
        key = str(eid).strip().strip("[]")
        for ev in state["evidence"].values():
            if ev.eid == key:
                return {"ok": True, "eid": ev.eid, "label": ev.label,
                        "company": ev.company, "doc_type": ev.doc_type_label,
                        "version": ev.version, "text": ev.text}
        return {"ok": False, "error": f"证据池里没有 {key}"}

    if clause_no is None:
        return {"ok": False, "error": "需要 eid 或 clause_no"}

    # 条款号是标识符，直接走精确索引：不 embed、不查 Milvus、不 rerank。
    # 走完整检索会多花一次 embedding + 一次 rerank（约 0.5s），而且结果还未必更准。
    retriever = get_retriever()
    flt = _merge_filters(state, company=company, doc_type=None)
    hits = retriever.exact.search(f"第{clause_no}条", top_k=30, flt=flt)
    if not hits:
        return {"ok": False, "error": f"没找到第 {clause_no} 条"}

    # 同一章号在多家公司、多个版本里都有：优先非切分片段，再按版本从新到旧
    ranked = sorted(
        ((h, retriever.by_id[h.chunk_id]["metadata"]) for h in hits),
        key=lambda hm: (hm[1]["version"], not hm[1]["is_split"]),
        reverse=True,
    )
    chosen_hit, chosen = ranked[0]
    evidence = add_evidence(
        state, clause_id=chosen["clause_id"],
        text=retriever.full_text(chosen_hit.chunk_id),
        company=chosen["company"], doc_type_label=chosen["doc_type_label"],
        version=chosen["version"], label=chosen["label"], clause_no=chosen["clause_no"],
        pages=chosen["pages"], rects=chosen["rects"], score=chosen_hit.score,
    )

    companies = {m["company"] for _, m in ranked}
    result: dict[str, Any] = {
        "ok": True, "eid": evidence.eid, "label": evidence.label,
        "company": evidence.company, "doc_type": evidence.doc_type_label,
        "version": evidence.version, "text": evidence.text,
    }
    if len(companies) > 1 and not company:
        # 没指定公司时把其他候选也列出来，让模型知道存在歧义
        result["alternatives"] = [
            {"company": m["company"], "doc_type": m["doc_type_label"],
             "version": m["version"]}
            for _, m in ranked[1:6]
        ]
        result["note"] = "多家公司都有这一条，已返回版本最新的一条；需要别的公司请加 company 参数。"
    return result


def list_documents(state: AgentState, company: str | None = None) -> dict[str, Any]:
    seen: set[tuple] = set()
    rows: list[dict] = []
    for chunk in get_retriever().chunks:
        meta = chunk["metadata"]
        key = (meta["company"], meta["doc_type_label"], meta["version"])
        if key in seen:
            continue
        if company and meta["company"] != company:
            continue
        seen.add(key)
        rows.append({"company": meta["company"], "doc_type": meta["doc_type_label"],
                     "version": meta["version"]})
    rows.sort(key=lambda r: (r["company"], r["doc_type"], r["version"]))
    return {"ok": True, "count": len(rows), "documents": rows[:80]}


_DISPATCH = {
    "search_docs": search_docs,
    "open_clause": open_clause,
    "list_documents": list_documents,
}


def dispatch(state: AgentState, name: str, args: dict) -> dict[str, Any]:
    """工具调度。任何异常都转成 ok=False 的 observation，让模型自己决定下一步。"""
    fn = _DISPATCH.get(name)
    if fn is None:
        return {"ok": False, "error": f"未知工具 {name}"}
    try:
        return fn(state, **(args or {}))
    except Exception as exc:  # noqa: BLE001 - 工具失败不该炸掉整个 agent
        logger.warning("工具 %s 执行失败: %s", name, exc)
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
