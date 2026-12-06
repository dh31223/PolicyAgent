"""Milvus 后端：建表 + 写入 + 稠密检索 + 计数。

契约在 `retrieve/types.py` 的 `VectorStore` 里：

    add(chunks: Sequence[dict], rebuild: bool = False) -> int
    search(vector, top_k, flt: Filters | None) -> list[Hit]
    count() -> int

设计要点：

1. **主键是 chunk_id，不是 clause_id**
   长条款会被切成 C43#p1 / C43#p2，用 clause_id 当主键会互相覆盖。

2. **两个文本字段分工**
   content   = 上下文前缀 + 条号 + 正文，用于 embedding 和回显
   raw_text  = 条号 + 纯正文，**不带前缀**，用于 BM25
   前缀里"竞业达《公司章程》（2024-12）"这类词 df 极高，混进 BM25 会稀释正文权重。

3. **维度以 embedder 为准**
   建表时用 embedder.dim（未配置 EMBED_DIM 时自动探测一次），
   已存在的集合则反查 schema。两者对不上时在写入前就报错，别等到 insert 失败。

4. **重复写入是覆盖，不是追加**
   实测 Milvus Lite：同 chunk_id 再写一次，count 不变、内容是新的（后写胜出）。
   但 Milvus 官方并不保证主键唯一，集群上重复插入可能查到多份，
   所以换模型或改 schema 后仍然建议 rebuild=True。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from pymilvus import DataType, Function, FunctionType, MilvusClient

from policy_agent.config import EMBED_DIM
from policy_agent.embedding import Embedder
from policy_agent.retrieve.types import Filters, Hit


def _quote(value: str) -> str:
    """转义进表达式的字符串字面量。"""
    return str(value).replace("\\", "\\\\").replace('"', '\\"')


def build_expr(flt: Filters | None) -> str:
    """Filters → Milvus 过滤表达式。

    两个容易写错的地方：
      1. **没有 "== *" 这种通配写法**。不存在的条件应该整条省掉，
         写成 company == * 是去匹配字面量星号，结果就是 0 条。
      2. **字符串必须带引号**：company == 竞业达 会解析失败。
    """
    if flt is None:
        return ""

    parts: list[str] = []
    if flt.company:
        parts.append(f'company == "{_quote(flt.company)}"')
    if flt.doc_type:
        parts.append(f'doc_type == "{_quote(flt.doc_type)}"')
    if flt.version:
        parts.append(f'version == "{_quote(flt.version)}"')
    if flt.clause_no is not None:
        parts.append(f"clause_no == {int(flt.clause_no)}")
    if flt.as_of:
        # 时间旅行：只看该日期之前生效的版本。
        # schema 里没有 as_of 字段，用 version 的字典序比较（"2024-12" <= "2024-06" 为假）。
        parts.append(f'version <= "{_quote(flt.as_of)}"')
    return " and ".join(parts)


class MilvusStore:
    INSERT_BATCH = 500

    def __init__(self, uri: str = "vector/policy.db", collection: str = "clauses",
                 embedder: Embedder | None = None, dim: int | None = None):
        # Milvus Lite 不会自动建父目录，默认的 vector/ 首次运行时不存在
        Path(uri).parent.mkdir(parents=True, exist_ok=True)

        self.uri = uri
        self.collection = collection
        self.embedder = embedder or Embedder()
        self.client = MilvusClient(uri)

        if self.client.has_collection(collection):
            self.dim = dim or EMBED_DIM or self._collection_dim()
        else:
            # 建表前必须知道维度：配置里有就用，没有就探测一次
            self.dim = dim or EMBED_DIM or self.embedder.dim
            self._create_collection()

        self.client.load_collection(collection)

    # ---------------- 写入 ----------------

    def add(self, chunks: Sequence[dict], rebuild: bool = False) -> int:
        """把检索单元写进 Milvus，返回写入条数。

        chunks 每项形如 {"chunk_id": ..., "content": ..., "metadata": {...}}。
        rebuild=True 会先 drop 再重建（schema 变更后必须用它，否则旧集合结构不匹配）。
        """
        if not chunks:
            return 0

        if rebuild:
            if self.client.has_collection(self.collection):
                self.client.drop_collection(self.collection)
            self._create_collection()
            self.client.load_collection(self.collection)

        rows = [self._to_row(c) for c in chunks]

        # 只 embed content（带上下文前缀）；raw_text 只给 BM25
        vectors = self.embedder.encode([r["content"] for r in rows])
        if vectors and len(vectors[0]) != self.dim:
            raise ValueError(
                f"向量维度 {len(vectors[0])} 与集合维度 {self.dim} 不一致。"
                f"换过 embedding 模型的话，需要 add(..., rebuild=True) 重建集合。")
        # strict=True：向量条数和行数必须一致，不一致说明 embedding 少返了
        for row, vector in zip(rows, vectors, strict=True):
            row["vector"] = vector

        inserted = 0
        for start in range(0, len(rows), self.INSERT_BATCH):
            batch = rows[start:start + self.INSERT_BATCH]
            self.client.insert(self.collection, batch)
            inserted += len(batch)

        self.client.flush(self.collection)
        return inserted

    def count(self) -> int:
        result = self.client.query(self.collection, filter="", output_fields=["count(*)"])
        return int(result[0]["count(*)"]) if result else 0

    def search(self, vector: Sequence[float], top_k: int,
               flt: Filters | None = None) -> list[Hit]:
        """稠密召回。**只负责稠密这一路**，不要在这里做混合检索。

        为什么不用 Milvus 的 hybrid_search + RRFRanker：
          BM25 我们已经在应用层做了（bm25.py），精确通道也在应用层。
          如果这里再融合一次，等于 RRF 套 RRF，而且每一路的召回数无法单独统计——
          评测时就分不清"稠密到底贡献了多少"。
          融合统一在 retrieve/search.py 里做。

        过滤必须下推成 expr，不能取回来再在 Python 里筛（top-k 会被裁空）。
        """
        expr = build_expr(flt)
        results = self.client.search(
            collection_name=self.collection,
            data=[[float(x) for x in vector]],
            anns_field="vector",
            limit=top_k,
            filter=expr,          # pymilvus 3.x 的 MilvusClient 用 filter=（老版本是 expr=）
            output_fields=["chunk_id"],
            search_params={"metric_type": "COSINE"},
        )

        hits: list[Hit] = []
        for rank, item in enumerate(results[0], start=1):
            entity = item.get("entity") or {}
            chunk_id = entity.get("chunk_id") or item.get("id")
            hits.append(Hit(str(chunk_id), float(item["distance"]), "dense", rank))
        return hits

    # ---------------- 内部 ----------------

    @staticmethod
    def _to_row(chunk: dict) -> dict:
        """检索单元 → Milvus 行。注意 INT64 字段不接受 None。"""
        meta = chunk["metadata"]
        return {
            "chunk_id": chunk["chunk_id"],
            "content": chunk["content"],
            "raw_text": f"{meta['label']} {meta['raw_text']}",
            "clause_id": meta["clause_id"],
            "company": meta["company"],
            "doc_type": meta["doc_type"],
            "version": meta["version"],
            "label": meta["label"],
            "clause_no": int(meta["clause_no"]),
            "chapter_no": int(meta["chapter_no"] or 0),
            "page": int(meta["page"] or 0),
            "is_split": bool(meta["is_split"]),
            "ref_only": bool(meta["ref_only"]),
            "announce_date": meta["announce_date"],
        }

    def _collection_dim(self) -> int:
        info = self.client.describe_collection(self.collection)
        for field in info["fields"]:
            if field["name"] == "vector":
                return int(field["params"]["dim"])
        raise RuntimeError("集合里找不到 vector 字段")

    def _create_collection(self) -> None:
        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)

        schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=128)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=self.dim)
        schema.add_field("content", DataType.VARCHAR, max_length=8192)      # 回显 + embedding
        schema.add_field("raw_text", DataType.VARCHAR, max_length=2048,     # BM25 输入
                         enable_analyzer=True,
                         analyzer_params={"tokenizer": "jieba"})
        schema.add_field("clause_id", DataType.VARCHAR, max_length=128)
        schema.add_field("company", DataType.VARCHAR, max_length=64)
        schema.add_field("doc_type", DataType.VARCHAR, max_length=64)
        schema.add_field("version", DataType.VARCHAR, max_length=32)
        schema.add_field("label", DataType.VARCHAR, max_length=32)
        schema.add_field("clause_no", DataType.INT64)
        schema.add_field("chapter_no", DataType.INT64)
        schema.add_field("page", DataType.INT64)
        schema.add_field("is_split", DataType.BOOL)
        schema.add_field("ref_only", DataType.BOOL)
        schema.add_field("announce_date", DataType.VARCHAR, max_length=32)
        schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)

        schema.add_function(Function(
            name="bm25", function_type=FunctionType.BM25,
            input_field_names=["raw_text"], output_field_names=["sparse"]))

        self.client.create_collection(self.collection, schema=schema)

        idx = self.client.prepare_index_params()
        # 5090 条的量级，FLAT 精确且够快；HNSW 的近似误差在评测阶段是负担
        idx.add_index(field_name="vector", index_type="FLAT", metric_type="COSINE")
        idx.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX",
                      metric_type="BM25")
        self.client.create_index(self.collection, idx)
