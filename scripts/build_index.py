"""全量写入 Milvus：5090 个检索单元 → vector/policy.db。

    python scripts/build_index.py            # 增量写入（同主键覆盖）
    python scripts/build_index.py --rebuild  # 重建集合
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from policy_agent.retrieve.milvus_store import MilvusStore  # noqa: E402
from policy_agent.retrieve.search import load_chunks  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="只写前 N 条（调试用）")
    parser.add_argument("--uri", default=str(ROOT / "vector" / "policy.db"))
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    chunks = load_chunks(ROOT / "corpus" / "chunks.jsonl")
    if args.limit:
        chunks = chunks[:args.limit]
    print(f"待写入 {len(chunks)} 个检索单元")

    t0 = time.perf_counter()
    store = MilvusStore(uri=args.uri)
    print(f"集合维度 {store.dim}，当前 {store.count()} 条")

    n = store.add(chunks, rebuild=args.rebuild)
    print(f"写入 {n} 条，耗时 {time.perf_counter() - t0:.1f}s，集合内 {store.count()} 条")


if __name__ == "__main__":
    main()
