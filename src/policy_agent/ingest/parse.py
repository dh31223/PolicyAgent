"""PDF → 结构化文档树（章 / 节 / 条 / 项），每条带页码与 bbox。

三条设计决定，都来自对 57 份真实文件的版面取证：

1. 先把 fragment 拼回"视觉行"
   PyMuPDF 把 `第一条` 和它的正文切成两个 fragment（x 坐标不同、y 相同），
   而 `第十五条 正文…` 却是一个 fragment。同一页里两种都有。
   按 y 分组、按 x 排序拼起来，两种排版就走同一条路径，正则不需要关心差异。

2. 目录按页跳过
   目录里的 `第一章 总则 ......... 1` 会被误认成正文章节。
   判据是点线密度，而不是"前两页"，因为不同公司目录页数不同。

3. 条号必须严格递增
   正文里会出现 "依照第十九条的规定" 这类引用，当它恰好行首时会伪装成新条款。
   出现 <= 上一条的编号，一律当作正文引用，不新开节点。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

CN_NUM = "〇零一二三四五六七八九十百千"
RE_CHAPTER = re.compile(rf"^第([{CN_NUM}\d]+)章[ \t　]*(.*)$")
RE_SECTION = re.compile(rf"^第([{CN_NUM}\d]+)节[ \t　]*(.*)$")
RE_CLAUSE = re.compile(rf"^第([{CN_NUM}\d]+)条[ \t　]*(.*)$")
RE_ITEM = re.compile(r"^[（(][一二三四五六七八九十]+[）)]")
RE_PAGE_NO = re.compile(r"^\d{1,4}$")
RE_LEADER = re.compile(r"(\.{3,}|…{2,}|·{3,}|．{3,})")

# 加粗排版会把数字拆开："第 三十 条"。匹配前先归一化。
RE_MARKER_SPACED = re.compile(
    rf"第[ \t　]*([{CN_NUM}\d](?:[ \t　]*[{CN_NUM}\d])*)[ \t　]*([章节条])")


def normalize_markers(text: str) -> str:
    """把 "第 三十 条" 归一化成 "第三十条"。"""
    return RE_MARKER_SPACED.sub(
        lambda m: "第" + re.sub(r"[ \t　]", "", m.group(1)) + m.group(2), text)

_DIGITS = {"〇": 0, "零": 0, "一": 1, "二": 2, "三": 3, "四": 4,
           "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_UNITS = {"十": 10, "百": 100, "千": 1000}


def cn2int(s: str) -> int:
    """中文数字 → 整数。兼容 "一百二十" 与 "120"。解析不了返回 0。"""
    s = s.strip().replace(" ", "")
    if not s:
        return 0
    if s.isdigit():
        return int(s)
    total, section, number = 0, 0, 0
    for ch in s:
        if ch in _DIGITS:
            number = _DIGITS[ch]
        elif ch in _UNITS:
            section += (number or 1) * _UNITS[ch]
            number = 0
        else:
            return 0
    return total + section + number


@dataclass
class Row:
    """一条视觉行：同一 y 上的所有 fragment 按 x 拼起来。"""
    text: str
    page: int          # 1-based
    bbox: tuple[float, float, float, float]
    size: float


@dataclass
class Clause:
    no: int
    label: str
    text: str = ""
    chapter: int | None = None
    section: int | None = None
    rects: list[dict] = field(default_factory=list)   # [{page, bbox}]
    items: list[str] = field(default_factory=list)
    renumbered: bool = False   # 原文编号重复，解析时按 +1 修正

    @property
    def pages(self) -> list[int]:
        return [r["page"] for r in self.rects]

    @property
    def node_id(self) -> str:
        return f"C{self.no}"


# ---------------------------------------------------------------- 行流构建


def _page_rows(page: pymupdf.Page) -> list[Row]:
    """把一页的所有 fragment 按 y 聚成视觉行。"""
    frags: list[tuple[float, float, float, float, str, float]] = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = "".join(s["text"] for s in line["spans"])
            if not text.strip():
                continue
            x0, y0, x1, y1 = line["bbox"]
            size = max(s["size"] for s in line["spans"])
            frags.append((y0, x0, x1, y1, text, size))

    frags.sort(key=lambda f: (round(f[0]), f[1]))

    rows: list[Row] = []
    current: list[tuple] = []
    for frag in frags:
        if current and abs(frag[0] - current[0][0]) > 2.0:
            rows.append(_merge(current))
            current = []
        current.append(frag)
    if current:
        rows.append(_merge(current))
    return rows


def _merge(frags: list[tuple]) -> Row:
    frags = sorted(frags, key=lambda f: f[1])
    parts = [frags[0][4]]
    for prev, cur in zip(frags, frags[1:], strict=False):
        # 同一视觉行内两块之间的水平空隙较大时补一个空格，避免"第一章总则"
        parts.append(" " if cur[1] - prev[2] > 4 else "")
        parts.append(cur[4])
    return Row(
        text="".join(parts).strip(),
        page=frags[0][0] * 0,   # 占位，调用方覆盖
        bbox=(min(f[1] for f in frags), min(f[0] for f in frags),
              max(f[2] for f in frags), max(f[3] for f in frags)),
        size=max(f[5] for f in frags),
    )


def build_rows(doc: pymupdf.Document) -> tuple[list[Row], dict]:
    """全文行流 + 页眉页脚剔除。"""
    raw: list[Row] = []
    for pno, page in enumerate(doc, start=1):
        for row in _page_rows(page):
            row.page = pno
            raw.append(row)

    # 页眉页脚判据一：同一文本出现在 >=40% 的页面上
    pages = len(doc)
    seen: dict[str, set[int]] = {}
    for r in raw:
        key = re.sub(r"\d+", "#", r.text)
        seen.setdefault(key, set()).add(r.page)
    repeated = {k for k, v in seen.items() if len(v) >= max(3, pages * 0.4)}

    # 判据二：纯页码，且落在页面上下 10% 的带内
    def is_margin(row: Row) -> bool:
        h = doc[row.page - 1].rect.height
        return row.bbox[1] < h * 0.09 or row.bbox[3] > h * 0.91

    kept, dropped_header, dropped_pageno = [], 0, 0
    for r in raw:
        key = re.sub(r"\d+", "#", r.text)
        if key in repeated and is_margin(r):
            dropped_header += 1
        elif RE_PAGE_NO.match(r.text) and is_margin(r):
            dropped_pageno += 1
        else:
            kept.append(r)

    # 目录页整页跳过：点线密度是比"前两页"可靠的判据
    toc_pages = set()
    for pno in range(1, min(pages, 8) + 1):
        page_rows = [r for r in kept if r.page == pno]
        if not page_rows:
            continue
        leaders = sum(1 for r in page_rows if RE_LEADER.search(r.text))
        has_title = any(r.text.strip() in ("目录", "目 录") for r in page_rows)
        if has_title or leaders >= 3:
            toc_pages.add(pno)

    rows = [r for r in kept if r.page not in toc_pages]

    stats = {
        "pages": pages,
        "rows": len(rows),
        "dropped_header": dropped_header,
        "dropped_pageno": dropped_pageno,
        "toc_pages": sorted(toc_pages),
    }
    return rows, stats


# ---------------------------------------------------------------- 建树


def parse_document(pdf_path: Path) -> dict:
    doc = pymupdf.open(pdf_path)
    rows, stats = build_rows(doc)

    chapters: list[dict] = []
    sections: list[dict] = []
    clauses: list[Clause] = []

    cur_chapter: dict | None = None
    cur_section: dict | None = None
    cur_clause: Clause | None = None
    last_no = 0

    for row in rows:
        text = normalize_markers(row.text)
        if not text:
            continue

        m = RE_CHAPTER.match(text)
        if m and len(text) < 40 and "。" not in text:
            cur_chapter = {
                "no": cn2int(m.group(1)), "label": f"第{m.group(1)}章",
                "title": m.group(2).strip(),
                "page": row.page, "bbox": [round(v, 1) for v in row.bbox],
            }
            chapters.append(cur_chapter)
            cur_section = None
            cur_clause = None
            continue

        m = RE_SECTION.match(text)
        if m and len(text) < 40 and "。" not in text:
            cur_section = {
                "no": cn2int(m.group(1)), "label": f"第{m.group(1)}节",
                "title": m.group(2).strip(),
                "chapter": cur_chapter["no"] if cur_chapter else None,
                "page": row.page, "bbox": [round(v, 1) for v in row.bbox],
            }
            sections.append(cur_section)
            cur_clause = None
            continue

        m = RE_CLAUSE.match(text)
        if m:
            no = cn2int(m.group(1))
            rest = m.group(2).strip()
            renumbered = False
            # 只接受"紧接上一条"的编号。
            # 正文里会出现 "第一百一十三条" 这类引用，恰好行首时会伪装成新条款；
            # 一旦接受它，last_no 跳到 113，后面 2~112 就全被当成引用丢掉了。
            # 容差 3 是为了容纳真实的少量缺号，同时把大跳号（引用）挡在外面。
            if last_no < no <= last_no + 3:
                pass
            elif no == last_no and len(rest) >= 8 and not (clauses and clauses[-1].renumbered):
                # 原文编号写错（重复使用上一条的编号）。实测晓鸣股份《股东会议事规则》
                # 里出现了两个"第九条"，第二个本该是"第十条"。
                # 如果不拆开，两段内容会被并进同一条，引用定位就会指错。
                no = last_no + 1
                renumbered = True
            else:
                no = 0
            if no:
                last_no = no
                cur_clause = Clause(
                    no=no, label=f"第{m.group(1)}条", text=rest,
                    chapter=cur_chapter["no"] if cur_chapter else None,
                    section=cur_section["no"] if cur_section else None,
                )
                cur_clause.renumbered = renumbered
                clauses.append(cur_clause)
                cur_clause.rects.append(
                    {"page": row.page, "bbox": [round(v, 1) for v in row.bbox]})
                continue

        if cur_clause is None:
            continue  # 封面、标题、附注之类的前言

        # 续行：并入当前条款
        if RE_ITEM.match(text):
            cur_clause.items.append(text)
        cur_clause.text = (cur_clause.text + text).strip()
        _extend_rect(cur_clause, row)

    # 校验：条号连续性
    numbers = [c.no for c in clauses]
    expected = max(numbers) if numbers else 0
    missing = sorted(set(range(1, expected + 1)) - set(numbers))

    payload = {
        "meta": {
            "source_pdf": pdf_path.name,
            "pages": stats["pages"],
        },
        "chapters": chapters,
        "sections": sections,
        "clauses": [
            {
                "node_id": c.node_id,
                "no": c.no,
                "label": c.label,
                "chapter": c.chapter,
                "section": c.section,
                "text": c.text,
                "pages": c.pages,
                "rects": c.rects,
                "items": c.items,
                "renumbered": c.renumbered,
            }
            for c in clauses
        ],
        "quality": {
            **stats,
            "clauses": len(clauses),
            "expected_clauses": expected,
            "missing": missing,
            "missing_count": len(missing),
            "empty_text": sum(1 for c in clauses if len(c.text) < 2),
            "cross_page": sum(1 for c in clauses if len(set(c.pages)) > 1),
            "renumbered": sum(1 for c in clauses if c.renumbered),
        },
    }
    return payload


def _extend_rect(clause: Clause, row: Row) -> None:
    """同一页的续行并进同一个 rect，避免一条款存几十个矩形。"""
    for r in clause.rects:
        if r["page"] == row.page:
            x0, y0, x1, y1 = r["bbox"]
            r["bbox"] = [min(x0, round(row.bbox[0], 1)), min(y0, round(row.bbox[1], 1)),
                         max(x1, round(row.bbox[2], 1)), max(y1, round(row.bbox[3], 1))]
            return
    clause.rects.append({"page": row.page, "bbox": [round(v, 1) for v in row.bbox]})


def save(payload: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
