"""构造评测集。

标注策略：**从条款反向生成问题**。
    拿一条条款 → 让模型写一个"能且只能靠这条回答"的问题 → gold 就是这条条款。
这样标注是构造出来的，不需要人工核对，也不会陷入"模型自问自答"的循环
（问题由模型写，但正确答案由语料给定）。

三类样本：
    single_hop   单条定位，主体
    version      版本敏感（"2023 年时第 X 条怎么规定"）
    unanswerable 语料里根本没有答案（年假/报销/食堂），考拒答

清洗：多条公司共有的模板条款（"公司为永久存续的股份有限公司"）会被剔除，
否则 gold 不唯一，指标会失真。

    python eval/build_dataset.py
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from policy_agent.agent.tools import get_retriever  # noqa: E402
from policy_agent.models import get_llm  # noqa: E402

OUT = ROOT / "eval" / "dataset" / "questions.jsonl"
BATCH = 8
N_SINGLE = 40
N_VERSION = 10

UNANSWERABLE = [
    "公司员工每年有几天带薪年假？",
    "出差住宿标准是多少钱一晚？",
    "新员工试用期是多长时间？",
    "加班费按什么标准计算？",
    "公司食堂几点开饭？",
    "员工的体检套餐包含哪些项目？",
    "报销流程需要经过哪几级审批？",
    "公司年会在每年几月举办？",
    "女员工产假可以休多少天？",
    "公司的股票代码是多少？",
]

QUESTION_PROMPT = """下面有 {n} 条企业制度条款。请为每条写一个"员工会问的问题"。

要求：
1. 问题里不要出现"第X条"这类条款编号
2. 不要逐字照抄原文
3. 问题必须能且只能靠这一条条款回答
4. 长度 15-40 字，像真人提问
5. 不要提到公司名（让检索自己去找）

输出 JSON：{{"1": "问题", "2": "问题", ...}}，键是编号。"""


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", text)


def pick_clauses(chunks: list[dict]) -> list[dict]:
    """挑出适合出题的条款：单一公司独有、长度适中、非切分片段。"""
    owners: dict[str, set[str]] = defaultdict(set)
    for c in chunks:
        m = c["metadata"]
        owners[_norm(m["raw_text"])].add(m["company"])

    picked = []
    for c in chunks:
        m = c["metadata"]
        if m["is_split"] or m["ref_only"]:
            continue
        text = m["raw_text"].strip()
        if not (60 <= len(text) <= 400):
            continue
        if len(owners[_norm(text)]) > 1:      # 多家公司都有 → gold 不唯一
            continue
        picked.append(c)
    return picked


def gen_questions(clauses: list[dict]) -> list[str]:
    llm = get_llm()
    questions: list[str] = []
    for start in range(0, len(clauses), BATCH):
        batch = clauses[start:start + BATCH]
        listing = "\n\n".join(
            f"{i}. （{c['metadata']['company']}·{c['metadata']['doc_type_label']}）"
            f"{c['metadata']['raw_text'][:280]}"
            for i, c in enumerate(batch, start=1)
        )
        data = llm.json(QUESTION_PROMPT.format(n=len(batch)) + "\n\n" + listing)
        for i in range(1, len(batch) + 1):
            q = str(data.get(str(i)) or "").strip()
            if 8 <= len(q) <= 80 and "第" not in q[:3]:
                questions.append(q)
        print(f"  已生成 {len(questions)} / {len(clauses)}")
    return questions


def build_single_hop(chunks: list[dict]) -> list[dict]:
    candidates = pick_clauses(chunks)
    random.seed(42)
    picked = random.sample(candidates, min(N_SINGLE, len(candidates)))
    questions = gen_questions(picked)

    records = []
    for i, (chunk, question) in enumerate(zip(picked, questions, strict=False), start=1):
        m = chunk["metadata"]
        records.append({
            "qid": f"single-{i:03d}",
            "type": "single_hop",
            "question": question,
            "gold": [{"company": m["company"], "doc_type": m["doc_type"],
                      "clause_no": m["clause_no"]}],
            "match": "clause",
        })
    return records


def build_version(chunks: list[dict]) -> list[dict]:
    """版本题：同一公司两个版本里同一条款内容不同，问指定年份的那一版。"""
    by_key: dict[tuple, dict] = defaultdict(dict)
    for c in chunks:
        m = c["metadata"]
        if m["doc_type"] != "charter" or m["is_split"]:
            continue
        by_key[(m["company"], m["clause_no"])][m["version"]] = m

    records = []
    for (company, clause_no), versions in sorted(by_key.items()):
        if len(versions) < 2:
            continue
        ordered = sorted(versions)
        older, newer = ordered[0], ordered[-1]
        a, b = versions[older]["raw_text"], versions[newer]["raw_text"]
        if _norm(a) == _norm(b) or not (40 <= len(a) <= 300):
            continue
        year = older[:4]
        records.append({
            "qid": f"version-{len(records) + 1:03d}",
            "type": "version",
            "question": f"{company}在{year}年时，《公司章程》第{clause_no}条是怎么规定的？",
            "gold": [{"company": company, "doc_type": "charter",
                      "clause_no": clause_no, "version": older}],
            "match": "version",
        })
        if len(records) >= N_VERSION:
            break
    return records


def build_unanswerable() -> list[dict]:
    return [{
        "qid": f"unans-{i:03d}", "type": "unanswerable",
        "question": q, "gold": [], "match": "none",
    } for i, q in enumerate(UNANSWERABLE, start=1)]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    chunks = get_retriever().chunks
    print(f"语料 {len(chunks)} 个检索单元")

    print("生成单跳问题…")
    single = build_single_hop(chunks)
    print(f"单跳 {len(single)} 条")

    version = build_version(chunks)
    print(f"版本 {len(version)} 条")

    unans = build_unanswerable()

    records = single + version + unans
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts: dict[str, int] = defaultdict(int)
    for r in records:
        counts[r["type"]] += 1
    print(f"\n写出 {len(records)} 条 → {OUT}")
    print("分布:", dict(counts))


if __name__ == "__main__":
    main()
