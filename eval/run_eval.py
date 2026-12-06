"""检索消融评测：dense / keyword / hybrid / hybrid+rerank 四档对比。

指标（都在条款粒度上算）：
    Recall@5   前 5 条里有没有 gold 条款
    MRR        第一个正确结果排第几
    延迟        单次检索平均耗时

版本题要求命中的是**指定版本**，单跳题只要求 company+doc_type+clause_no 对上
（同一公司同一文件类型下条号唯一，版本不同但内容相同也算对）。

    python eval/run_eval.py
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from policy_agent.agent.nodes import parse_question  # noqa: E402
from policy_agent.models import get_embedder, get_reranker  # noqa: E402
from policy_agent.retrieve.milvus_store import MilvusStore  # noqa: E402
from policy_agent.retrieve.search import HybridRetriever, load_chunks  # noqa: E402

QUESTIONS = ROOT / "eval" / "dataset" / "questions.jsonl"
REPORT = ROOT / "eval" / "report.md"
TOP_K = 5


def load_questions() -> list[dict]:
    with QUESTIONS.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def gold_keys(record: dict) -> list[tuple]:
    keys = []
    for g in record["gold"]:
        base = (g["company"], g["doc_type"], g["clause_no"])
        keys.append(base + (g["version"],) if record["match"] == "version" else base)
    return keys


def meta_key(meta: dict, record: dict) -> tuple:
    base = (meta["company"], meta["doc_type"], meta["clause_no"])
    return base + (meta["version"],) if record["match"] == "version" else base


class DenseOnly:
    """纯稠密通道：直接查 Milvus，不掺精确/Bm25。"""

    def __init__(self, chunks: list[dict]):
        self.store = MilvusStore()
        self.by_id = {c["chunk_id"]: c for c in chunks}
        self.embedder = get_embedder()

    def search(self, query, flt, k):
        hits = self.store.search(self.embedder.encode_query(query), k, flt)
        return [self.by_id[h.chunk_id]["metadata"] for h in hits]


class HybridSearcher:
    """把 HybridRetriever 的 RetrievalResult 收敛成"元数据列表"，与 DenseOnly 对齐。"""

    def __init__(self, retriever: HybridRetriever):
        self.r = retriever

    def search(self, query, flt, k):
        result = self.r.search(query, flt=flt, top_k=k)
        return [self.r.by_id[h.chunk_id]["metadata"] for h in result.hits]


def evaluate(searcher, questions: list[dict], companies: set[str]) -> dict:
    per_type: dict[str, list[tuple[float, float]]] = defaultdict(list)
    latencies: list[float] = []

    for record in questions:
        if record["match"] == "none":      # 不可答题不参与检索指标
            continue
        flt = parse_question(record["question"], companies)
        t0 = time.perf_counter()
        metas = searcher.search(record["question"], flt, TOP_K)
        latencies.append((time.perf_counter() - t0) * 1000)

        gold = set(gold_keys(record))
        retrieved = [meta_key(m, record) for m in metas]
        recall = 1.0 if any(k in gold for k in retrieved) else 0.0
        mrr = 0.0
        for rank, key in enumerate(retrieved, start=1):
            if key in gold:
                mrr = 1.0 / rank
                break
        per_type[record["type"]].append((recall, mrr))

    summary = {"by_type": {}, "total": {}, "latency_ms": sum(latencies) / len(latencies)}
    all_pairs: list[tuple[float, float]] = []
    for qtype, pairs in per_type.items():
        summary["by_type"][qtype] = {
            "n": len(pairs),
            "recall@5": sum(p[0] for p in pairs) / len(pairs),
            "mrr": sum(p[1] for p in pairs) / len(pairs),
        }
        all_pairs.extend(pairs)
    if all_pairs:
        summary["total"] = {
            "n": len(all_pairs),
            "recall@5": sum(p[0] for p in all_pairs) / len(all_pairs),
            "mrr": sum(p[1] for p in all_pairs) / len(all_pairs),
        }
    return summary


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    questions = load_questions()
    chunks = load_chunks(ROOT / "corpus" / "chunks.jsonl")
    companies = {c["metadata"]["company"] for c in chunks}
    print(f"问题 {len(questions)} 条，检索单元 {len(chunks)} 个\n")

    embedder = get_embedder()
    store = MilvusStore()

    searchers = {
        "dense": DenseOnly(chunks),
        "keyword": HybridSearcher(HybridRetriever(chunks)),
        "hybrid": HybridSearcher(HybridRetriever(chunks, store=store,
                                                 embedder=embedder.encode_query)),
        "hybrid+rerank": HybridSearcher(HybridRetriever(
            chunks, store=store, embedder=embedder.encode_query,
            reranker=get_reranker())),
    }

    results: dict[str, dict] = {}
    for name, searcher in searchers.items():
        print(f"评测 {name} …")
        results[name] = evaluate(searcher, questions, companies)

    lines = ["# 检索消融评测", "", f"问题数 {len(questions)}，top-{TOP_K}", ""]
    lines.append("| 方案 | 单跳 Recall@5 | 单跳 MRR | 版本 Recall@5 | 版本 MRR "
                 "| 总体 Recall@5 | 总体 MRR | 平均延迟 |")
    lines.append("|---|---|---|---|---|---|---|---|")

    for name, r in results.items():
        s = r["by_type"].get("single_hop", {"recall@5": 0, "mrr": 0})
        v = r["by_type"].get("version", {"recall@5": 0, "mrr": 0})
        t = r["total"]
        lines.append(
            f"| {name} | {s['recall@5']:.3f} | {s['mrr']:.3f} "
            f"| {v['recall@5']:.3f} | {v['mrr']:.3f} "
            f"| **{t['recall@5']:.3f}** | **{t['mrr']:.3f}** | {r['latency_ms']:.0f} ms |")
        print(f"  {name:14} recall@5={t['recall@5']:.3f}  mrr={t['mrr']:.3f}")

    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n报告 → {REPORT}")


if __name__ == "__main__":
    main()
