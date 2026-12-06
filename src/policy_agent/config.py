"""全局配置：路径与采集参数。

路径以项目根为锚（src/policy_agent/config.py 往上三层），
这样从任意工作目录运行都不会把文件写到奇怪的地方。
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# 数据根目录。源码运行时即项目根；安装为包或容器内运行时用 POLICY_AGENT_HOME 指定。
_DEFAULT_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(os.getenv("POLICY_AGENT_HOME") or _DEFAULT_ROOT).resolve()

CORPUS_DIR = PROJECT_ROOT / "corpus"
RAW_DIR = CORPUS_DIR / "raw"
PARSED_DIR = CORPUS_DIR / "parsed"
MANIFEST_PATH = CORPUS_DIR / "manifest.csv"

EVAL_DIR = PROJECT_ROOT / "eval"
DATASET_DIR = EVAL_DIR / "dataset"

# ---- 巨潮资讯网公开披露接口 ----
CNINFO_BASE = "https://www.cninfo.com.cn"
REQUEST_DELAY = 0.8   # 秒；对公开站点限速是硬要求，别为了快把它关掉
REQUEST_TIMEOUT = 30
CORPUS_START = "2021-01-01"
MAX_PAGES = 80        # 单公司公告翻页上限，防止死循环

# ---- 条款识别 ----
CN_NUM = "〇零一二三四五六七八九十百千"
CLAUSE_PATTERN = rf"^[ \t　]*第([{CN_NUM}\d]+)条[ \t　]*"
CHAPTER_PATTERN = rf"^[ \t　]*第([{CN_NUM}\d]+)章[ \t　]*"


def ensure_dirs() -> None:
    for d in (RAW_DIR, PARSED_DIR, DATASET_DIR):
        d.mkdir(parents=True, exist_ok=True)

# ---- 模型配置 ----
# .env 里既有新命名（CHAT_/EMBED_/RERANK_），也有旧项目留下的（DS_/EMBEDDING_），
# 这里做别名回退：新名字优先，读不到再用旧的。避免为了改个变量名去动密钥文件。


def _env(*names: str, default: str = "") -> str:
    """按顺序取第一个非空环境变量。

    兼容两种加载方式：python-dotenv 会剥离值两侧引号，docker --env-file 不会，
    因此这里统一去掉空白与包裹的引号，避免 URL 末尾多出一个引号导致连接失败。
    """
    for n in names:
        value = os.getenv(n)
        if value:
            return value.strip().strip("\"'").strip()
    return default


# 对话模型
CHAT_MODEL = _env("CHAT_MODEL", "DS_MODEL_NAME")
CHAT_BASE_URL = _env("CHAT_BASE_URL", "DS_BASE_URL") or None
CHAT_API_KEY = _env("CHAT_API_KEY", "DS_API_KEY")
CHAT_TEMPERATURE = float(_env("CHAT_TEMPERATURE", default="0.2"))

# 向量模型
EMBED_MODEL = _env("EMBED_MODEL", "EMBEDDING_MODEL")
EMBED_BASE_URL = _env("EMBED_BASE_URL", "EMBEDDING_BASE_URL") or None
EMBED_API_KEY = _env("EMBED_API_KEY", "EMBEDDING_API_KEY")
# 0 / 未设置 = 首次调用时自动探测真实维度（各家模型维度不同，猜错建表就废了）
EMBED_DIM = int(_env("EMBED_DIM", default="0") or 0)
# 单批上限，默认 16；部分服务商限制为 20 条，超出时由 Embedder 自动拆分
EMBED_BATCH_SIZE = int(_env("EMBED_BATCH_SIZE", default="16") or 16)

# 重排模型
RERANK_MODEL = _env("RERANK_MODEL")
RERANK_BASE_URL = _env("RERANK_BASE_URL") or None
RERANK_API_KEY = _env("RERANK_API_KEY")
RERANK_PATH = _env("RERANK_PATH", default="/v1/rerank")
# cohere（OpenAI/Jina/SiliconFlow 风格）/ dashscope（百炼、通义）/ auto
RERANK_STYLE = _env("RERANK_STYLE", default="auto")

DIM = EMBED_DIM or 1024  # 兼容旧引用








