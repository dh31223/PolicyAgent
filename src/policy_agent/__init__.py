"""PolicyAgent —— 企业制度知识库 Agent。

分层（对应 src/policy_agent 下的子包）：
    ingest    采集与解析：PDF → 带页码的结构化文档树
    index     索引构建：条款级切分、混合索引、引用图
    retrieve  检索：混合召回、元数据/时间/权限过滤、重排
    agent     手写 Agent 循环与工具
    verify    引用校验、冲突检测
    api       FastAPI 服务与 SSE
"""

__version__ = "0.1.0"
