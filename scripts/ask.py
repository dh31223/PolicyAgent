"""问一个问题，走完整条工作流。

    python scripts/ask.py "对外担保的审批权限是多少"
    python scripts/ask.py "宝色股份2022年的对外担保规定" --trace
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from policy_agent.agent.graph import build_graph, warmup  # noqa: E402
from policy_agent.agent.state import new_state  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--trace", action="store_true", help="打印执行轨迹")
    parser.add_argument("--warmup", action="store_true", default=True)
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.warmup:
        print("预热检索器…")
        warmup()

    graph = build_graph()
    t0 = time.perf_counter()
    out = graph.invoke(new_state(args.question))
    elapsed = time.perf_counter() - t0

    print(f"\n问题：{args.question}")
    print(f"状态：{out.get('status', 'answered')}｜耗时 {elapsed:.1f}s"
          f"｜步数 {out.get('steps', 0)}｜工具 {out.get('tool_calls', 0)}"
          f"｜证据 {len(out.get('evidence') or {})}")

    print("\n" + "=" * 60)
    print(out.get("answer") or "（无回答）")
    print("=" * 60)

    citations = out.get("citations") or []
    if citations:
        print("\n引用：")
        for c in citations:
            page = f" 第 {c.page} 页" if c.page else ""
            print(f"  [{c.eid}] {c.company}《{c.doc_type_label}》"
                  f"（{c.version}）{c.label}{page}")

    issues = (out.get("verify") or {}).get("issues") or []
    if issues:
        print("\n校验未通过的原因：")
        for issue in issues:
            print("  - " + issue)

    if args.trace:
        print("\n轨迹：")
        for line in out.get("trace") or []:
            print("  " + line)


if __name__ == "__main__":
    main()
