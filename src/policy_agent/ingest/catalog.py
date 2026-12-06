"""语料目录：目标公司与文档类型。

为什么把"文档类型"做成显式枚举，而不是靠文件名事后猜：
    检索阶段"这条属于哪类制度"本身就是过滤条件——问关联交易时不该召回信息披露制度。
    类型必须在入库那一刻确定，并落进 manifest。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Company:
    name: str
    code: str


@dataclass(frozen=True)
class DocType:
    key: str
    label: str
    keywords: tuple[str, ...]
    keep_versions: int = 1     # 每家公司保留最近几个版本
    match_all: bool = False    # True: 所有关键词都要命中


# 5 家：4 深市 + 1 沪市，用来验证跨市场抓取；不刻意同行业，
# 避免同一行业章程模板高度雷同，减少"不同公司规定不同"这类对照题的样本价值。
COMPANIES: tuple[Company, ...] = (
    Company("竞业达", "003005"),
    Company("晓鸣股份", "300967"),
    Company("宝色股份", "300402"),
    Company("特锐德", "300001"),
    Company("晋西车轴", "600495"),
)

# 顺序即优先级：先判断更难区分的类型，避免被更宽的关键词抢走。
DOC_TYPES: tuple[DocType, ...] = (
    DocType("charter_amendment_table", "章程修订对照表",
            ("章程", "对照表"), keep_versions=2, match_all=True),
    DocType("charter", "公司章程", ("公司章程",), keep_versions=3),
    DocType("shareholders_rules", "股东(大)会议事规则",
            ("股东大会议事规则", "股东会议事规则")),
    DocType("board_rules", "董事会议事规则", ("董事会议事规则",)),
    DocType("supervisor_rules", "监事会议事规则", ("监事会议事规则",)),
    DocType("independent_director", "独立董事工作制度",
            ("独立董事工作制度", "独立董事制度")),
    DocType("related_party", "关联交易管理制度",
            ("关联交易管理制度", "关联交易决策制度", "关联交易管理办法")),
    DocType("external_guarantee", "对外担保管理制度",
            ("对外担保管理制度", "对外担保决策制度", "对外担保管理办法")),
    DocType("raised_funds", "募集资金管理制度",
            ("募集资金管理制度", "募集资金管理办法")),
    DocType("information_disclosure", "信息披露管理制度",
            ("信息披露管理制度", "信息披露事务管理制度", "信息披露管理办法")),
    DocType("insider", "内幕信息知情人登记管理制度",
            ("内幕信息知情人登记管理制度", "内幕信息知情人管理制度",
             "内幕信息知情人登记备案制度")),
)

# 命中这些词的标题一律不是"制度正文"，而是公告、意见、议案、草案等衍生文件。
# "关于" / "买卖" / "债券" / "激励" 是实测踩出来的误判：
#   特锐德「关于2026年限制性股票激励计划内幕信息知情人及激励对象买卖公司股票」
#   晓鸣股份「信用类债券信息披露事务管理制度」
# 都含着关键词，但都不是我们想要的那份制度。
EXCLUDE_WORDS = (
    "公告", "议案", "摘要", "意见", "问询", "回复", "说明", "通知",
    "承诺", "提名人", "候选人", "决议", "修正案", "草案", "目录",
    "关于", "买卖", "债券", "激励", "提示性",
)


def classify(title: str) -> DocType | None:
    """把公告标题映射到文档类型；命中不了返回 None。

    先做排除，再做关键词匹配：像《关于修订〈公司章程〉的公告》这种标题
    包含"公司章程"，但它不是章程正文。
    """
    if any(w in title for w in EXCLUDE_WORDS):
        return None
    for dt in DOC_TYPES:
        hit = (all if dt.match_all else any)(kw in title for kw in dt.keywords)
        if hit:
            return dt
    return None
