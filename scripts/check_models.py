"""启动自检：三个模型能不能通、延迟多少、维度对不对。

    python scripts/check_models.py

不会打印任何密钥，只显示模型名和结果。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from policy_agent.config import (  # noqa: E402
    CHAT_BASE_URL,
    CHAT_MODEL,
    EMBED_BASE_URL,
    EMBED_MODEL,
    RERANK_BASE_URL,
    RERANK_MODEL,
)
from policy_agent.models import get_embedder, get_llm, get_reranker, missing_config  # noqa: E402


def ok(msg: str) -> None:
    print(f"  [OK]   {msg}")


def bad(msg: str) -> None:
    print(f"  [FAIL] {msg}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    missing = missing_config()
    if missing:
        print("未配置:", ", ".join(missing))
        print("（RERANK_* 是可选项，缺了只影响重排）\n")

    print(f"对话模型  {CHAT_MODEL} @ {CHAT_BASE_URL}")
    try:
        t0 = time.perf_counter()
        text = get_llm().complete("只回答两个字：收到")
        ok(f"{time.perf_counter() - t0:.2f}s → {text.strip()[:20]}  用量 {get_llm().last_usage}")
    except Exception as exc:  # noqa: BLE001
        bad(f"{type(exc).__name__}: {str(exc)[:120]}")

    print(f"\n向量模型  {EMBED_MODEL} @ {EMBED_BASE_URL}")
    try:
        emb = get_embedder()
        t0 = time.perf_counter()
        vec = emb.encode(["对外担保应当经董事会审议"])[0]
        ok(f"{time.perf_counter() - t0:.2f}s → {len(vec)} 维")
    except Exception as exc:  # noqa: BLE001
        bad(f"{type(exc).__name__}: {str(exc)[:120]}")

    print(f"\n重排模型  {RERANK_MODEL} @ {RERANK_BASE_URL}")
    reranker = get_reranker()
    if reranker is None:
        print("  [SKIP] 未配置 RERANK_MODEL / RERANK_BASE_URL")
    else:
        try:
            from policy_agent.retrieve.types import Hit

            cands = [
                (Hit("a", 1.0, "bm25", 1), "公司对外提供担保，应当经董事会审议。"),
                (Hit("b", 1.0, "bm25", 2), "公司股份的发行实行公平公正的原则。"),
            ]
            t0 = time.perf_counter()
            out = reranker("对外担保谁审批", cands, top_k=2)
            ok(f"{time.perf_counter() - t0:.2f}s → 第一名 {out[0].chunk_id} (score {out[0].score})")
        except Exception as exc:  # noqa: BLE001
            bad(f"{type(exc).__name__}: {str(exc)[:120]}")


if __name__ == "__main__":
    main()
