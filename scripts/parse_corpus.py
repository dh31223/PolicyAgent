"""批量解析语料 → corpus/parsed/*.json + 体检报告。

    python scripts/parse_corpus.py                 # 全量
    python scripts/parse_corpus.py --only 003005   # 只跑一家
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from policy_agent.config import MANIFEST_PATH, PARSED_DIR, RAW_DIR  # noqa: E402
from policy_agent.ingest.parse import parse_document, save  # noqa: E402

REPORT = PARSED_DIR / "_report.md"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="", help="只处理代码以此开头的公司")
    args = parser.parse_args()

    with MANIFEST_PATH.open(encoding="utf-8-sig") as f:
        manifest = list(csv.DictReader(f))

    if args.only:
        manifest = [m for m in manifest if m["code"].startswith(args.only)]

    rows, total_clauses, failures = [], 0, []

    for m in manifest:
        pdf = RAW_DIR / Path(m["local_path"]).name
        if not pdf.exists():
            failures.append((m["local_path"], "缺少 PDF"))
            continue

        # 对照表是表格，不该走条款解析
        if m["doc_type"] == "charter_amendment_table":
            rows.append((m, None, "跳过：表格文档"))
            continue

        payload = parse_document(pdf)
        payload["meta"].update({
            "company": m["company"], "code": m["code"],
            "doc_type": m["doc_type"], "doc_type_label": m["doc_type_label"],
            "version": m["version"], "announce_date": m["announce_date"],
            "md5": m["md5"],
        })
        save(payload, PARSED_DIR / (pdf.stem + ".json"))

        q = payload["quality"]
        total_clauses += q["clauses"]
        note = ""
        if q["missing_count"]:
            note = f"缺号 {q['missing_count']}"
            failures.append((pdf.name, note))
        rows.append((m, q, note))

    # ---- 报告 ----
    lines = [
        "# 语料解析体检报告", "",
        f"文件数 {len(rows)}，解析出条款 {total_clauses} 条", "",
        "| 文件 | 页 | 条款 | 缺号 | 空条款 | 跨页 | 目录页 |",
        "|---|---|---|---|---|---|---|",
    ]
    for m, q, note in rows:
        if q is None:
            lines.append(f"| {m['local_path']} | {m['pages']} | — | — | — | — | {note} |")
            continue
        lines.append(
            f"| {Path(m['local_path']).name} | {q['pages']} | {q['clauses']} | "
            f"{q['missing_count']} | {q['empty_text']} | {q['cross_page']} | "
            f"{','.join(map(str, q['toc_pages'])) or '-'} |")

    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")

    print(f"解析完成：{len(rows)} 份，条款 {total_clauses} 条")
    print(f"报告 -> {REPORT}")
    if failures:
        print(f"\n需人工看 {len(failures)} 项：")
        for name, why in failures[:15]:
            print(f"  - {name}: {why}")


if __name__ == "__main__":
    main()
