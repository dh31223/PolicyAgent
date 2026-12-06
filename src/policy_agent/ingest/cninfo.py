"""巨潮资讯网公开披露接口的最小客户端。

只用标准库：抓数据不该为了一个 HTTP 请求引入新依赖。
限速、重试、PDF 魔数校验都写死在客户端里——对方是公开网站，礼貌爬取是硬要求，
不是可选优化。
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from policy_agent.config import CNINFO_BASE, MAX_PAGES, REQUEST_DELAY, REQUEST_TIMEOUT

_TZ = timezone(timedelta(hours=8))
_TAG_RE = re.compile(r"<[^>]+>")

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.cninfo.com.cn/",
}


@dataclass(frozen=True)
class Announcement:
    code: str
    name: str
    title: str
    date: str        # yyyy-mm-dd，公告日
    pdf_url: str
    aid: str


class CninfoClient:
    def __init__(self, delay: float = REQUEST_DELAY, timeout: int = REQUEST_TIMEOUT):
        self.delay = delay
        self.timeout = timeout
        self.requests = 0
        self._last = 0.0

    # ---------- 内部 ----------

    def _throttle(self) -> None:
        wait = self.delay - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()

    def _post(self, path: str, data: dict) -> dict:
        body = urllib.parse.urlencode(data).encode()
        headers = {
            **_HEADERS,
            "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
        }
        last: Exception | None = None
        for attempt in range(3):
            self._throttle()
            try:
                req = urllib.request.Request(CNINFO_BASE + path, data=body, headers=headers)
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8")
                self.requests += 1
                return json.loads(raw)
            except Exception as exc:  # noqa: BLE001 - 网络错误一律重试
                last = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"请求失败 {path}: {last}") from last

    # ---------- 对外 ----------

    def resolve_org(self, name: str) -> tuple[str, str] | None:
        """公司简称 → (证券代码, orgId)。orgId 是查询该公司公告的必要参数。"""
        items = self._post(
            "/new/information/topSearch/query", {"keyWord": name, "maxNum": "10"}
        )
        for item in items or []:
            if item.get("category") == "A股":
                return item["code"], item["orgId"]
        return None

    def announcements(self, code: str, org_id: str, start: str, end: str) -> list[Announcement]:
        """拉取一家公司在时间窗内的全部公告（自动翻页）。"""
        out: list[Announcement] = []
        for page in range(1, MAX_PAGES + 1):
            data = self._post("/new/hisAnnouncement/query", {
                "pageNum": str(page), "pageSize": "30", "column": "szse",
                "tabName": "fulltext", "plate": "", "stock": f"{code},{org_id}",
                "searchkey": "", "secid": "", "category": "", "trade": "",
                "seDate": f"{start}~{end}", "sortName": "", "sortType": "",
                "isHLtitle": "true",
            })
            batch = data.get("announcements") or []
            out.extend(self._to_ann(a) for a in batch)
            if not data.get("hasMore") or not batch:
                break
        return out

    def download(self, url: str, dest: Path) -> Path:
        last: Exception | None = None
        for attempt in range(3):
            self._throttle()
            try:
                req = urllib.request.Request(url, headers=_HEADERS)
                with urllib.request.urlopen(req, timeout=max(self.timeout, 60)) as resp:
                    data = resp.read()
                self.requests += 1
                # 校验魔数：有些接口失败会返回 HTML 错误页，存下来才发现是 500 字
                if not data.startswith(b"%PDF"):
                    raise ValueError("响应不是 PDF（前 8 字节不匹配）")
                dest.write_bytes(data)
                return dest
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"下载失败 {url}: {last}") from last

    @staticmethod
    def _to_ann(a: dict) -> Announcement:
        ts = int(a["announcementTime"]) / 1000
        dt = datetime.fromtimestamp(ts, _TZ)
        return Announcement(
            code=a["secCode"],
            name=a["secName"],
            title=_TAG_RE.sub("", a.get("announcementTitle") or "").strip(),
            date=dt.strftime("%Y-%m-%d"),
            pdf_url="https://static.cninfo.com.cn/" + a["adjunctUrl"],
            aid=str(a["announcementId"]),
        )
