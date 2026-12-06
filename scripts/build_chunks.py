"""文档树 → 检索单元，落盘为 JSONL 并自检。

    python scripts/build_chunks.py
    → corpus/chunks.jsonl        （每行一个检索单元）
    → corpus/parsed/_chunks.md   （自检报告）
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from policy_agent.config import PARSED_DIR  # noqa: E402
from policy_agent.index.documents import (  # noqa: E402
    MAX_CHARS, MIN_CHARS, build_documents, validate,
)

OUT = PARSED_DIR.parent / "chunks.jsonl"
REPORT = PARSED_DIR / "_chunks.md"


def main() -> None:
    trees = sorted(PARSED_DIR.glob("*.json"))
    all_docs, all_issues, rows = [], [], []

    for p in trees:
        tree = json.loads(p.read_text(encoding="utf-8"))
        docs = build_documents(tree)
        issues = validate(tree, docs)
        all_docs.extend(docs)
        all_issues.extend((p.stem, i) for i in issues)

        rows.append({
            "file": p.stem,
            "clauses": len(tree["clauses"]),
            "chunks": len(docs),
            "split": sum(1 for d in docs if d.metadata["is_split"]),
            "ref": sum(1 for d in docs if d.metadata["ref_only"]),
            "issues": len(issues),
        })

    with OUT.open("w", encoding="utf-8") as f:
        for d in all_docs:
            f.write(json.dumps(
                {"chunk_id": d.metadata["chunk_id"],
                 "content": d.page_content,
                 "metadata": d.metadata},
                ensure_ascii=False) + "\n")

    lens = [len(d.metadata["raw_text"]) for d in all_docs]
    split_docs = [d for d in all_docs if d.metadata["is_split"]]
    parents = len({d.metadata["parent_id"] for d in split_docs})

    lines = [
        "# 检索单元（chunk）自检报告", "",
        f"- 输入条款 {sum(r['clauses'] for r in rows)} 条（{len(rows)} 份文档）",
        f"- 输出检索单元 {len(all_docs)} 个",
        f"- 其中长条款二次切分：{parents} 条 → {len(split_docs)} 段",
        f"- ref_only（<{MIN_CHARS} 字）：{sum(1 for d in all_docs if d.metadata['ref_only'])} 个",
        f"- 长度：中位 {median(lens):.0f} / 均值 {sum(lens)/len(lens):.0f} / 最长 {max(lens)}",
        f"- 自检问题：**{len(all_issues)}** 项", "",
        "## 逐文件", "",
        "| 文件 | 条款 | 单元 | 切分段 | ref | 问题 |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['file']} | {r['clauses']} | {r['chunks']} | "
                     f"{r['split']} | {r['ref']} | {r['issues']} |")

    if all_issues:
        lines += ["", "## 问题明细", ""]
        for name, issue in all_issues[:50]:
            lines.append(f"- `{name}`: {issue}")

    REPORT.write_text("\n".join(lines), encoding="utf-8")

    print(f"检索单元 {len(all_docs)} 个 → {OUT}")
    print(f"长条款 {parents} 条切成 {len(split_docs)} 段；"
          f"ref_only {sum(1 for d in all_docs if d.metadata['ref_only'])} 个")
    print(f"长度 中位 {median(lens):.0f} 均值 {sum(lens)/len(lens):.0f} 最长 {max(lens)}")
    print(f"自检问题 {len(all_issues)} 项")
    for name, issue in all_issues[:10]:
        print(f"  - {name}: {issue}")

    bad = [r for r in rows if r["chunks"] - r["clauses"] - 0 > 0]
    print(f"\n发生切分的文件 {len(bad)} 份")


if __name__ == "__main__":
    main()
