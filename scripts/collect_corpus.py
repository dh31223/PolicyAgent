"""采集全量语料。

    python scripts/collect_corpus.py --dry-run     # 只看会抓哪些，不下载
    python scripts/collect_corpus.py               # 真抓
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from policy_agent.ingest.crawl import collect  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="从巨潮资讯网采集制度文档语料")
    parser.add_argument("--dry-run", action="store_true", help="只打印选中清单，不下载")
    parser.add_argument("--delay", type=float, default=0.8, help="请求间隔秒数")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    collect(dry_run=args.dry_run, delay=args.delay)


if __name__ == "__main__":
    main()
