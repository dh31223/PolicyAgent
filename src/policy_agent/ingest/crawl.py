"""语料采集编排：公司 → 公告 → 分类 → 选版本 → 下载 → manifest。

选版本策略按文档类型区分：
    章程保留最近 3 个版本（做 as_of 时间检索必需的素材），
    修订对照表保留 2 个（用来自动构造评测集），
    其余制度各留最新 1 版。
"""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import pymupdf

from policy_agent.config import (
    CLAUSE_PATTERN,
    CORPUS_START,
    MANIFEST_PATH,
    RAW_DIR,
    ensure_dirs,
)
from policy_agent.ingest.catalog import COMPANIES, DOC_TYPES, DocType, classify
from policy_agent.ingest.cninfo import Announcement, CninfoClient

VERSION_RE = re.compile(r"(20\d{2})\s*年(?:\s*(\d{1,2})\s*月)?")
CLAUSE_RE = re.compile(CLAUSE_PATTERN, re.MULTILINE)

MANIFEST_FIELDS = [
    "company", "code", "doc_type", "doc_type_label", "version", "announce_date",
    "pages", "clauses", "chars", "size_kb", "md5", "pdf_url", "local_path",
]


@dataclass
class Row:
    company: str
    code: str
    doc_type: str
    doc_type_label: str
    version: str
    announce_date: str
    pages: int
    clauses: int
    chars: int
    size_kb: int
    md5: str
    pdf_url: str
    local_path: str


def version_of(title: str, announce_date: str) -> str:
    """从标题里抠版本号；抠不到就退化成公告年月。

    "公司章程（2024年12月修订）" → 2024-12
    "独立董事工作制度"           → 2025-12（公告日）
    """
    m = VERSION_RE.search(title)
    if m:
        year, month = m.group(1), m.group(2)
        return f"{year}-{int(month):02d}" if month else year
    return announce_date[:7]


def select_versions(anns: list[Announcement], doc_type: DocType) -> list[Announcement]:
    """按版本去重，保留最近的 keep_versions 个版本。"""
    picked: list[Announcement] = []
    seen: set[str] = set()
    for a in sorted(anns, key=lambda x: x.date, reverse=True):
        v = version_of(a.title, a.date)
        if v in seen:
            continue
        seen.add(v)
        picked.append(a)
        if len(picked) >= doc_type.keep_versions:
            break
    return picked


def inspect_pdf(path: Path) -> tuple[int, int, int]:
    """返回 (页数, 条款数, 正文字符数)。条款数在这里就统计，
    是为了在采集阶段就发现"某类文档解析不动"的问题，而不是等到建索引时。"""
    doc = pymupdf.open(path)
    text = "\n".join(p.get_text("text") for p in doc)
    return len(doc), len(CLAUSE_RE.findall(text)), len(text)


def md5_of(path: Path) -> str:
    h = hashlib.md5()  # noqa: S324 - 只做内容去重，不用于安全
    h.update(path.read_bytes())
    return h.hexdigest()


def collect(dry_run: bool = False, delay: float = 0.8) -> list[Row]:
    ensure_dirs()
    client = CninfoClient(delay=delay)
    today = datetime.now().strftime("%Y-%m-%d")
    rows: list[Row] = []
    seen_md5: dict[str, str] = {}

    for company in COMPANIES:
        print(f"\n=== {company.name} ({company.code}) ===")
        resolved = client.resolve_org(company.name)
        if resolved is None:
            print("  !! 找不到该公司，跳过")
            continue
        code, org_id = resolved

        anns = client.announcements(code, org_id, CORPUS_START, today)
        print(f"  公告 {len(anns)} 条")

        buckets: dict[str, list[Announcement]] = {}
        for a in anns:
            dt = classify(a.title)
            if dt is not None:
                buckets.setdefault(dt.key, []).append(a)

        for dt in DOC_TYPES:
            chosen = select_versions(buckets.get(dt.key, []), dt)
            if not chosen:
                print(f"  - {dt.label:24} 无")
                continue
            for a in chosen:
                version = version_of(a.title, a.date)
                tag = f"{a.date} {version} {a.title[:34]}"
                if dry_run:
                    print(f"  + {dt.label:24} {tag}")
                    continue

                dest = RAW_DIR / f"{code}_{dt.key}_{version}_{a.aid}.pdf"
                try:
                    if not dest.exists():
                        client.download(a.pdf_url, dest)
                    pages, clauses, chars = inspect_pdf(dest)
                except Exception as exc:  # noqa: BLE001 - 单份失败不该中断整轮
                    print(f"  x {dt.label:24} 失败: {exc}")
                    continue

                digest = md5_of(dest)
                if digest in seen_md5:
                    dest.unlink(missing_ok=True)
                    print(f"  = {dt.label:24} 与 {seen_md5[digest]} 内容相同，去重")
                    continue
                seen_md5[digest] = dest.name

                rows.append(Row(
                    company=company.name, code=code, doc_type=dt.key,
                    doc_type_label=dt.label, version=version,
                    announce_date=a.date, pages=pages, clauses=clauses, chars=chars,
                    size_kb=dest.stat().st_size // 1024, md5=digest,
                    pdf_url=a.pdf_url, local_path=str(dest.relative_to(RAW_DIR.parent)),
                ))
                print(f"  + {dt.label:24} {pages:3}页 {clauses:4}条 {tag}")

    if not dry_run and rows:
        write_manifest(rows)
        print_summary(rows, client.requests)
    return rows


def write_manifest(rows: list[Row]) -> None:
    # utf-8-sig：带 BOM，Excel 直接双击打开不乱码
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow(asdict(r))


def print_summary(rows: list[Row], requests: int) -> None:
    print(f"\n{'=' * 60}")
    print(f"共 {len(rows)} 份文档，{sum(r.size_kb for r in rows) / 1024:.1f} MB，"
          f"{sum(r.clauses for r in rows)} 条条款，{requests} 次请求")
    print(f"manifest: {MANIFEST_PATH}")

    print("\n按公司 / 类型：")
    companies = sorted({r.company for r in rows})
    for c in companies:
        sub = [r for r in rows if r.company == c]
        print(f"  {c}: {len(sub)} 份 / {sum(r.clauses for r in sub)} 条")

    print("\n按类型：")
    for dt in DOC_TYPES:
        sub = [r for r in rows if r.doc_type == dt.key]
        if sub:
            print(f"  {dt.label:24} {len(sub):2} 份")
