"""检索演示：只看两路（精确 + BM25），稠密通道等 Milvus 接上。

    python scripts/search_demo.py "对外担保的审批权限" --company 竞业达
    python scripts/search_demo.py "第三十七条"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from policy_agent.retrieve.search import HybridRetriever, load_chunks  # noqa: E402
from policy_agent.retrieve.types import Filters  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--company", default=None)
    parser.add_argument("--doc-type", default=None)
    parser.add_argument("--as-of", default=None, help="只看该日期前生效的版本")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    chunks = load_chunks(ROOT / "corpus" / "chunks.jsonl")
    retriever = HybridRetriever(chunks)

    flt = Filters(company=args.company, doc_type=args.doc_type, as_of=args.as_of)
    result = retriever.search(args.query, flt=flt, top_k=args.top_k)
    print(f"查询: {args.query}\n{result.render(n=args.top_k)}\n")

    print("每路召回数:", result.per_channel)


if __name__ == "__main__":
    main()
