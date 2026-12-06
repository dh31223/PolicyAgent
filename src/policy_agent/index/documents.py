"""文档树 → 检索单元（Document）。

核心判断：**文档树不是直接向量化的对象。**
树是"结构"，向量化需要"语义单元"和"检索文本"，中间还差一步切分。
但这一步不是按字符数切，而是按结构切：

    索引单元 = 条款       （不是段落、不是整篇、不是固定 600 字）

实测 5002 条条款，只有 3% 需要额外处理，其余结构已经切好了。

需要额外处理的三种情况：
  1. 太长：> MAX_CHARS 的条款按"项"或句子二次切，用 clause_id 指回原条款；
     每段有独立 chunk_id，否则进索引会主键冲突。
  2. 太短：< MIN_CHARS 的多是"见第X条"这类指引条款，标记 ref_only，
     单独向量化没有意义，靠引用图补全。
  3. 没有上下文：单独一条"第三十七条"在向量空间里和别的条款无法区分，
     所以 embedding 前要拼「公司 + 文件 + 版本 + 章节路径」。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

MIN_CHARS = 20      # 低于此长度标记为 ref_only
MAX_CHARS = 800     # 高于此长度二次切分
MIN_TAIL = 80       # 末段短于此值时并回上一段，避免出现没头没尾的碎片

RE_ITEM_SPLIT = re.compile(r"(?=[（(][一二三四五六七八九十]+[）)])")
RE_SENT_SPLIT = re.compile(r"(?<=[。；])")


@dataclass
class Doc:
    """和 langchain_core.documents.Document 同构：page_content + metadata。

    自己定义而不是直接依赖 LangChain，是因为这里只需要一个数据容器；
    需要时可以用 to_langchain() 转过去。
    """
    page_content: str
    metadata: dict = field(default_factory=dict)


def _clean(s: str) -> str:
    """标题里常见排版空格（"第一节 董  事"），收敛成单个。"""
    return re.sub(r"\s+", " ", s or "").strip()


def _chapter_path(clause: dict, chapters: dict[int, dict],
                  sections: dict[tuple[int, int], dict]) -> str:
    parts = []
    ch_no = clause.get("chapter")
    ch = chapters.get(ch_no or -1)
    if ch:
        parts.append(_clean(f"{ch['label']} {ch['title']}"))
    # 节号每章重新从"第一节"开始，必须用 (章号, 节号) 联合定位，
    # 只按节号查会被后面章节的同名节覆盖。
    sec = sections.get((ch_no or -1, clause.get("section") or -1))
    if sec:
        parts.append(_clean(f"{sec['label']} {sec['title']}"))
    return " > ".join(p for p in parts if p)


def _pack(parts: list[str], limit: int) -> list[str]:
    """贪心装箱，最后一段过短时并回上一段。"""
    chunks: list[str] = []
    buf = ""
    for p in parts:
        if buf and len(buf) + len(p) > limit:
            chunks.append(buf)
            buf = p
        else:
            buf += p
    if buf:
        chunks.append(buf)
    if len(chunks) > 1 and len(chunks[-1]) < MIN_TAIL:
        tail = chunks.pop()
        chunks[-1] += tail
    return chunks


def _force_split(text: str, limit: int) -> list[str]:
    """装箱后仍超长的，继续按句切；句子也切不动就硬切。

    不加深这一层的话，只要有一个"项"本身超过 800 字，装箱会把它整段留下，
    产出的单元就超过 embedding 的理想输入长度（实测 3 个 1021~1031 字的片段）。
    """
    if len(text) <= limit:
        return [text]
    sents = [s for s in RE_SENT_SPLIT.split(text) if s.strip()]
    if len(sents) > 1:
        packed = _pack(sents, limit)
        if len(packed) > 1:
            out: list[str] = []
            for c in packed:
                out.extend(_force_split(c, limit))
            return out
    return [text[i:i + limit] for i in range(0, len(text), limit)]


def split_long(text: str, limit: int = MAX_CHARS) -> list[str]:
    """按项 → 按句 → 硬切，三级降级。

    先按"项"是因为（一）（二）本身就是作者划的语义边界，切完每段还自带序号，
    单独看也说得通。句子边界是次优选择。
    """
    items = [c for c in RE_ITEM_SPLIT.split(text) if c.strip()]
    if len(items) > 1:
        return [s for c in _pack(items, limit) for s in _force_split(c, limit)]

    sents = [s for s in RE_SENT_SPLIT.split(text) if s.strip()]
    if len(sents) > 1:
        return [s for c in _pack(sents, limit) for s in _force_split(c, limit)]

    return [text[i:i + limit] for i in range(0, len(text), limit)]


def build_documents(tree: dict) -> list[Doc]:
    """一份文档树 → 检索单元列表。"""
    meta = tree["meta"]
    chapters = {c["no"]: c for c in tree.get("chapters", [])}
    sections = {(s.get("chapter"), s["no"]): s for s in tree.get("sections", [])}

    base = {
        "company": meta.get("company", ""),
        "code": meta.get("code", ""),
        "doc_type": meta.get("doc_type", ""),
        "doc_type_label": meta.get("doc_type_label", ""),
        "version": meta.get("version", ""),
        "announce_date": meta.get("announce_date", ""),
        "source_pdf": meta.get("source_pdf", ""),
    }

    docs: list[Doc] = []
    for c in tree.get("clauses", []):
        text = c["text"].strip()
        if not text:
            continue

        path = _chapter_path(c, chapters, sections)
        # 上下文前缀：让"第三十七条"在向量空间里有身份
        prefix = (f"{base['company']}《{base['doc_type_label']}》"
                  f"（{base['version']}）{path}").strip()

        clause_id = f"{base['code']}:{base['doc_type']}:{base['version']}:{c['node_id']}"
        common = {
            **base,
            "chapter_no": c.get("chapter"),
            "section_no": c.get("section"),
            "clause_no": c["no"],
            "label": c["label"],
            "clause_id": clause_id,
            "page": c["pages"][0] if c["pages"] else None,
            "pages": c["pages"],
            "rects": c["rects"],
            "char_len": len(text),
            "ref_only": len(text) < MIN_CHARS,
            "numbering_fixed": c.get("renumbered", False),
        }

        if len(text) <= MAX_CHARS:
            docs.append(Doc(
                page_content=f"{prefix}\n{c['label']} {text}",
                metadata={**common, "chunk_id": clause_id, "is_split": False,
                          "part": 1, "parts": 1, "parent_id": None,
                          "raw_text": text},
            ))
            continue

        parts = split_long(text)
        for i, part in enumerate(parts, start=1):
            docs.append(Doc(
                page_content=f"{prefix}\n{c['label']}（第{i}/{len(parts)}段） {part}",
                metadata={**common, "chunk_id": f"{clause_id}#p{i}", "is_split": True,
                          "part": i, "parts": len(parts), "parent_id": clause_id,
                          "raw_text": part},
            ))

    return docs


def validate(tree: dict, docs: list[Doc]) -> list[str]:
    """产出自检：不丢字、全覆盖、不超长、主键唯一。

    这四条是切割环节唯一能自动化验证的东西，缺一条就说明有内容在流水线里消失了。
    """
    issues: list[str] = []

    by_clause: dict[str, list[Doc]] = {}
    for d in docs:
        by_clause.setdefault(d.metadata["clause_id"], []).append(d)

    expected = {f"{tree['meta'].get('code','')}:{tree['meta'].get('doc_type','')}:"
                f"{tree['meta'].get('version','')}:{c['node_id']}"
                for c in tree.get("clauses", []) if c["text"].strip()}
    got = set(by_clause)
    if expected - got:
        issues.append(f"未覆盖条款 {len(expected - got)} 条")
    if got - expected:
        issues.append(f"多出条款 {len(got - expected)} 条")

    chunk_ids = [d.metadata["chunk_id"] for d in docs]
    if len(chunk_ids) != len(set(chunk_ids)):
        issues.append(f"chunk_id 重复 {len(chunk_ids) - len(set(chunk_ids))} 个")

    for c in tree.get("clauses", []):
        cid = f"{tree['meta'].get('code','')}:{tree['meta'].get('doc_type','')}:" \
              f"{tree['meta'].get('version','')}:{c['node_id']}"
        parts = by_clause.get(cid)
        if not parts:
            continue
        joined = "".join(p.metadata["raw_text"] for p in parts)
        original = c["text"].strip()
        if _normalize(joined) != _normalize(original):
            issues.append(f"{c['node_id']} 切分后文本不一致（{len(joined)} vs {len(original)}）")
        for p in parts:
            if len(p.metadata["raw_text"]) > MAX_CHARS * 1.15:
                issues.append(f"{p.metadata['chunk_id']} 超长 {len(p.metadata['raw_text'])}")

    return issues


def _normalize(s: str) -> str:
    return re.sub(r"\s+", "", s)


def to_langchain(doc: Doc):
    """需要接 LangChain 生态时用这个；平时不必引入依赖。"""
    from langchain_core.documents import Document

    md = {k: v for k, v in doc.metadata.items() if k != "rects"}
    return Document(page_content=doc.page_content, metadata=md)
