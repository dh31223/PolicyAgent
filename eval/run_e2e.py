"""端到端评测：跑完整工作流，测答案层面的指标。

三项：
    引用命中率   gold 条款是否出现在 citations 里（检索对 + 真的引用了）
    拒答准确率   不可答题是否被拒答（而不是硬编一个答案）
    开销        平均耗时 / 工具调用次数

样本量小（默认 10 条），因为每条要跑一整轮 LLM。

    python eval/run_e2e.py
    python eval/run_e2e.py --single 6 --version 2 --unans 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from policy_agent.agent.graph import build_graph, warmup  # noqa: E402
from policy_agent.agent.state import new_state  # noqa: E402
from policy_agent.retrieve.search import load_chunks  # noqa: E402

QUESTIONS = ROOT / "eval" / "dataset" / "questions.jsonl"
REPORT = ROOT / "eval" / "report_e2e.md"

# 不可答题的正确行为有两种：拒答，或"带引用地说明无法确定"。
# 只看 status 会把后者判错——它其实是有依据的正确答案。
REFUSAL_HINTS = ("无法确定", "无法回答", "没有规定", "未规定", "未涉及", "不足以", "无法据此")


def pick(records: list[dict], single: int, version: int, unans: int) -> list[dict]:
    out: list[dict] = []
    for qtype, n in (("single_hop", single), ("version", version), ("unanswerable", unans)):
        out.extend([r for r in records if r["type"] == qtype][:n])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--single", type=int, default=6)
    parser.add_argument("--version", type=int, default=2)
    parser.add_argument("--unans", type=int, default=2)
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    records = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    sample = pick(records, args.single, args.version, args.unans)

    warmup()
    graph = build_graph()

    # clause_id → metadata，用来把 citations 反查成 (company, doc_type, clause_no)
    chunks = load_chunks(ROOT / "corpus" / "chunks.jsonl")
    by_clause = {c["metadata"]["clause_id"]: c["metadata"] for c in chunks}

    rows = []
    for record in sample:
        t0 = time.perf_counter()
        out = graph.invoke(new_state(record["question"]))
        elapsed = time.perf_counter() - t0

        cited = set()
        for c in out.get("citations") or []:
            meta = by_clause.get(c.clause_id)
            if meta:
                cited.add((meta["company"], meta["doc_type"], meta["clause_no"]))

        if record["match"] == "none":
            answer = out.get("answer") or ""
            soft = any(hint in answer for hint in REFUSAL_HINTS)
            ok = out.get("status") == "refused" or soft
            detail = f"status={out.get('status')}, 文本声明无法确定={soft}"
        else:
            gold = {(g["company"], g["doc_type"], g["clause_no"]) for g in record["gold"]}
            ok = bool(gold & cited)
            detail = f"citations={len(cited)}"

        rows.append({
            "qid": record["qid"], "type": record["type"], "ok": ok,
            "status": out.get("status"), "seconds": elapsed,
            "tools": out.get("tool_calls", 0), "detail": detail,
        })
        print(f"  {record['qid']:14} {'✓' if ok else '✗'} {elapsed:5.1f}s  {detail}")

    def rate(qtype: str) -> str:
        sub = [r for r in rows if r["type"] == qtype]
        if not sub:
            return "—"
        return f"{sum(r['ok'] for r in sub)}/{len(sub)}"

    total = len(rows)
    lines = [
        "# 端到端评测", "",
        f"样本 {total} 条", "",
        "| 指标 | 结果 |",
        "|---|---|",
        f"| 单跳·引用命中 | {rate('single_hop')} |",
        f"| 版本·引用命中 | {rate('version')} |",
        f"| 不可答·正确拒答 | {rate('unanswerable')} |",        f"| 平均耗时 | {sum(r['seconds'] for r in rows) / total:.1f} s |",
        f"| 平均工具调用 | {sum(r['tools'] for r in rows) / total:.1f} |", "",
        "## 明细", "",
        "| qid | 类型 | 结果 | 状态 | 耗时 | 工具 | 说明 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['qid']} | {r['type']} | {'✓' if r['ok'] else '✗'} | "
                     f"{r['status']} | {r['seconds']:.1f}s | {r['tools']} | {r['detail']} |")

    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n报告 → {REPORT}")


if __name__ == "__main__":
    main()
