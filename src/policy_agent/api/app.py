"""FastAPI 服务：SSE 流式问答 + 条款原文截图。

三个端点：
    GET  /ask/stream?q=...   事件流（节点进度 + 最终答案）
    POST /api/ask            非流式，返回完整结果
    GET  /api/snippet        条款原文截图（引用点击后展示）

SSE 事件格式（每行 data: JSON）：
    {"type": "node",  "node": "agent", "info": "..."}     节点完成
    {"type": "final", "answer": "...", "citations": [...]} 最终结果
    {"type": "error", "message": "..."}
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager

import pymupdf
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from policy_agent.agent.graph import build_graph, warmup
from policy_agent.agent.state import AgentState, new_state
from policy_agent.config import PROJECT_ROOT
from policy_agent.retrieve.search import load_chunks

logger = logging.getLogger(__name__)

WEB_DIR = PROJECT_ROOT / "web"
RAW_DIR = PROJECT_ROOT / "corpus" / "raw"

_chunks: list[dict] | None = None
_graph = None


def chunks() -> list[dict]:
    global _chunks
    if _chunks is None:
        _chunks = load_chunks(PROJECT_ROOT / "corpus" / "chunks.jsonl")
    return _chunks


def graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 预热：加载 5090 个单元 + BM25 索引 + Milvus，避免第一个请求卡十秒
    await run_in_threadpool(warmup)
    await run_in_threadpool(graph)
    logger.info("warmup 完成")
    yield


app = FastAPI(title="PolicyAgent", lifespan=lifespan)

# 可选访问令牌：设置后 /api 与 /ask 需要携带 ?token= 或 X-Token 头。
# 通过隧道暴露到公网时建议开启。
ACCESS_TOKEN = os.getenv("POLICY_AGENT_TOKEN", "")


@app.middleware("http")
async def auth_middleware(request, call_next):
    if ACCESS_TOKEN and request.url.path.startswith(("/api/", "/ask")):
        supplied = request.query_params.get("token") or request.headers.get("x-token")
        if supplied != ACCESS_TOKEN:
            return JSONResponse({"detail": "unauthorized"}, status_code=401)
    return await call_next(request)


class AskRequest(BaseModel):
    question: str


def _citation(c) -> dict:
    return {
        "eid": c.eid, "clause_id": c.clause_id, "label": c.label,
        "company": c.company, "doc_type_label": c.doc_type_label,
        "version": c.version, "page": c.page,
    }


def _node_info(node: str, payload: dict) -> str:
    """把节点返回的片段压成给人看的一句话。"""
    if node == "parse_query":
        f = payload.get("filters")
        bits = []
        if getattr(f, "company", None):
            bits.append(f"公司={f.company}")
        if getattr(f, "doc_type", None):
            bits.append(f"类型={f.doc_type}")
        if getattr(f, "as_of", None):
            bits.append(f"时间<={f.as_of}")
        if getattr(f, "clause_no", None):
            bits.append(f"第 {f.clause_no} 条")
        return "、".join(bits) or "无额外过滤"
    if node == "agent":
        return (f"证据 {len(payload.get('evidence') or {})} 条，"
                f"{payload.get('steps', 0)} 步，{payload.get('tool_calls', 0)} 次工具")
    if node == "generate":
        return f"{len(payload.get('answer') or '')} 字，{len(payload.get('citations') or [])} 条引用"
    if node == "verify":
        info = payload.get("verify") or {}
        return "通过" if info.get("passed") else "；".join(info.get("issues") or [])[:120]
    if node == "repair":
        return "修正未通过的地方"
    if node == "warn":
        return "带警告返回"
    if node == "refuse":
        return "拒答"
    return ""


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.get("/ask/stream")
def ask_stream(q: str):
    """流式问答。用同步生成器，Starlette 会自动放到线程池里跑。"""
    if not q.strip():
        raise HTTPException(400, "q 不能为空")

    def event_stream():
        state = new_state(q)
        final: dict = {}
        try:
            for update in graph().stream(state, stream_mode="updates"):
                for node, payload in update.items():
                    if isinstance(payload, dict):
                        for key in ("answer", "citations", "status", "verify",
                                    "steps", "tool_calls", "evidence", "trace"):
                            if key in payload:
                                final[key] = payload[key]
                    yield _sse({"type": "node", "node": node,
                                "info": _node_info(node, payload if isinstance(payload, dict) else {})})

            yield _sse({
                "type": "final",
                "status": final.get("status", "answered"),
                "answer": final.get("answer", ""),
                "citations": [_citation(c) for c in (final.get("citations") or [])],
                "issues": (final.get("verify") or {}).get("issues") or [],
                "steps": final.get("steps", 0),
                "tool_calls": final.get("tool_calls", 0),
                "trace": final.get("trace") or [],
            })
        except Exception as exc:  # noqa: BLE001
            logger.exception("问答失败")
            yield _sse({"type": "error", "message": f"{type(exc).__name__}: {exc}"})

    return StreamingResponse(event_stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})


@app.post("/api/ask")
async def ask(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(400, "question 不能为空")

    def run() -> dict:
        return graph().invoke(new_state(req.question))

    out: AgentState = await run_in_threadpool(run)
    return {
        "status": out.get("status"),
        "answer": out.get("answer"),
        "citations": [_citation(c) for c in (out.get("citations") or [])],
        "issues": (out.get("verify") or {}).get("issues") or [],
        "trace": out.get("trace") or [],
    }


@app.get("/api/snippet")
def snippet(clause_id: str, scale: float = 2.0):
    """把某条条款在 PDF 上的区域渲染成 PNG，供前端展示原文。"""
    rows = [c for c in chunks() if c["metadata"]["clause_id"] == clause_id]
    if not rows:
        raise HTTPException(404, f"找不到条款 {clause_id}")

    meta = rows[0]["metadata"]
    pdf_path = RAW_DIR / meta["source_pdf"]
    if not pdf_path.exists():
        raise HTTPException(404, f"PDF 不存在：{meta['source_pdf']}")

    rects = [r for r in meta.get("rects") or [] if r.get("page")]
    if not rects:
        raise HTTPException(404, "该条款没有坐标信息")

    first = rects[0]
    doc = pymupdf.open(pdf_path)
    page = doc[first["page"] - 1]
    clip = pymupdf.Rect(first["bbox"])
    # 左右留一点边距，读起来更像原文
    clip = pymupdf.Rect(clip.x0 - 8, clip.y0 - 6, clip.x1 + 8, clip.y1 + 6)
    pix = page.get_pixmap(clip=clip, matrix=pymupdf.Matrix(scale, scale))
    return Response(content=pix.tobytes("png"), media_type="image/png",
                    headers={"Cache-Control": "public, max-age=3600"})


@app.get("/api/stats")
def stats():
    rows = chunks()
    return {
        "chunks": len(rows),
        "companies": sorted({c["metadata"]["company"] for c in rows}),
        "documents": len({c["metadata"]["source_pdf"] for c in rows}),
    }


@app.get("/")
def index():
    page = WEB_DIR / "index.html"
    if not page.exists():
        raise HTTPException(404, "前端未构建")
    return FileResponse(page)
