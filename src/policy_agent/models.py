"""三个模型的统一入口（懒加载单例）。

Embedder 需在入库与查询间共用，RerankClient 持有连接池，故统一为单例；
未配置 RERANK_* 时 get_reranker() 返回 None，退化为纯检索模式。

用法：
    from policy_agent.models import get_llm, get_embedder, get_reranker

    text = get_llm().complete("用一句话解释什么叫关联交易")
    vecs = get_embedder().encode(["条款一"])
    reranker = get_reranker()      # 未配置时为 None
"""

from __future__ import annotations

from typing import Any

from policy_agent.config import (
    CHAT_API_KEY,
    CHAT_MODEL,
    EMBED_API_KEY,
    EMBED_MODEL,
    RERANK_BASE_URL,
    RERANK_MODEL,
)
from policy_agent.embedding import Embedder
from policy_agent.llm import ChatModel
from policy_agent.rerank import RerankClient

_cache: dict[str, Any] = {}


def get_llm() -> ChatModel:
    if "llm" not in _cache:
        _cache["llm"] = ChatModel()
    return _cache["llm"]


def get_embedder() -> Embedder:
    if "embedder" not in _cache:
        _cache["embedder"] = Embedder()
    return _cache["embedder"]


def get_reranker() -> RerankClient | None:
    if "reranker" not in _cache:
        _cache["reranker"] = (
            RerankClient() if (RERANK_MODEL and RERANK_BASE_URL) else None
        )
    return _cache["reranker"]


def reset() -> None:
    """清空单例（测试用）。"""
    _cache.clear()


def missing_config() -> list[str]:
    """返回没配的项，给启动自检用。"""
    checks = {
        "CHAT_MODEL / DS_MODEL_NAME": CHAT_MODEL,
        "CHAT_API_KEY / DS_API_KEY": CHAT_API_KEY,
        "EMBED_MODEL / EMBEDDING_MODEL": EMBED_MODEL,
        "EMBED_API_KEY / EMBEDDING_API_KEY": EMBED_API_KEY,
        "RERANK_MODEL（可选）": RERANK_MODEL,
        "RERANK_BASE_URL（可选）": RERANK_BASE_URL,
    }
    return [name for name, value in checks.items() if not value]
