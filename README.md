# PolicyAgent · 企业制度知识库 Agent

面向董办、法务与合规场景的制度问答 Agent。答案落到「文件 - 章 - 条 - 页」级别的引用，
区分制度的历史版本，并在多份文件规定不一致时主动指出冲突，而不是挑一条硬答。

语料为 5 家 A 股上市公司公开披露的治理制度文件（57 份 PDF / 1274 页 / 5002 条条款）。

## 核心特性

- **条款级引用**：索引单元是条款而非定长窗口，答案中的 `[E1]` 可回溯到 PDF 指定页与坐标，
  前端点击即可查看原文截图。
- **三路混合检索**：条款号精确匹配 + jieba BM25 + Milvus 稠密向量，RRF 融合后重排。
- **版本感知**：同一份章程保留多个历史版本，支持「2023 年时这条是怎么规定的」这类时间过滤。
- **可校验的引用**：模型只能引用证据池中的编号，校验节点按编号回查原文，
  不合格时自动修补一次，仍不合格则带警告返回或拒答。
- **可复现的评测**：60 条评测集与四档检索消融，全部指标可由脚本重跑。

## 效果

```
问：宝色股份对外担保须经股东大会审议的情形有哪些

答：按 2025-07《公司章程》第五十五条及《股东会议事规则》第七条，须经董事会审议后
提交股东会审议的对外担保包括：①单笔担保额超过最近一期经审计净资产 10%；②……
                                                                                                                                
规定不一致之处：2021-04《对外担保管理制度》第十三条与 2025-07 章程在总额口径上不同；
2025-03/2023-12 旧章程第四十四条只列七项，无兜底条款 [E1][E11][E12][E17][E18]
```

检索消融（60 条评测集，top-5）：

| 方案 | 总体 Recall@5 | 总体 MRR | 平均延迟 |
|---|---|---|---|
| dense | 0.780 | 0.629 | 150 ms |
| keyword（精确 + BM25） | 0.760 | 0.607 | 27 ms |
| hybrid（RRF） | 0.860 | 0.657 | 138 ms |
| **hybrid + rerank** | **0.880** | **0.680** | 303 ms |

端到端抽样 10 条：单跳引用命中 5/5、版本题 2/2、不可答题正确拒答 3/3，
平均 28.4 s、6.0 次工具调用。

## 快速开始

```bash
conda activate langchain          # Python 3.11
export PYTHONPATH=src             # Windows PowerShell: $env:PYTHONPATH='src'

python scripts/collect_corpus.py  # 采集 57 份 PDF（约 4 分钟，受 0.8s 限速约束）
python scripts/parse_corpus.py    # PDF → 文档树
python scripts/build_chunks.py    # 文档树 → 检索单元
python scripts/build_index.py     # 写入 Milvus（约 3 分钟）

python scripts/ask.py "对外担保的审批权限是多少"
uvicorn policy_agent.api.app:app --port 8100   # 浏览器打开 http://127.0.0.1:8100
```

模型配置见 `.env.example`，需要三组：对话、向量、重排（重排可缺省）。
`python scripts/check_models.py` 可自检连通性与向量维度。

## 架构

```
PDF ──► 解析（章/节/条/项 + 页码 + bbox）
          │
          ▼
     条款切分（长条款二次切分，短条款标记 ref_only）
          │
          ▼
     三路索引 ──┬─ 条款号精确倒排
                ├─ jieba BM25
                └─ Milvus 稠密向量（1024 维）
          │
          ▼
     Agent 工作流（LangGraph）
       parse_query → agent（手写 ReAct 循环，调用 search_docs / open_clause）
                   → generate → verify → repair / warn / refuse
```

## 关键设计

**解析。** PyMuPDF 会把「第一条」与其正文拆成两个 fragment（x 不同、y 相同），
而别的条款又是整行内联。先按 y 分组、按 x 排序拼回视觉行，两种排版即可走同一套规则。
目录页按点线密度识别并整页跳过；条号只接受相邻编号，避免把正文中的
「依照第十九条」误判为条款起点。

**切分。** 索引单元取条款本身。5002 条条款中 97% 直接可用，其余两类单独处理：
超过 800 字的按项或句子二次切分（`chunk_id` 追加 `#pN`，保留 `clause_id` 指向原条款）；
不足 20 字的多为「见第X条」，标记 `ref_only` 不参与语义召回。
embedding 前统一拼接「公司 + 文件 + 版本 + 章节路径」前缀，否则不同文件中的同号条款无法区分。

**检索。** 条款号是标识符而非语义，走精确倒排；术语与数字靠 BM25；同义改写靠稠密向量。
三路分数量纲不同，用 RRF 按名次融合，避免归一化。过滤条件（公司、文件类型、版本、
时间上限）全部下推到召回层，否则 top-k 会被裁空。

**校验。** `evidence` 记录检索到的条款，`citations` 记录答案实际引用的条款，两者分离。
模型只能引用证据池中的 `[E1]` 编号，`verify` 节点先做规则检查（引用是否存在、
是否写进正文），再由 LLM 判断引用是否支撑结论。未通过则基于上一版答案修补一次，
仍不通过时返回结论并附上未核准点，只有在完全拿不出引用时才拒答。

**工程。** 三路召回与融合只依赖 `VectorStore` 协议，替换向量库不影响编排层；
Milvus 不可用时自动退化为精确 + BM25 两路，服务仍可启动。

## 评测

60 条评测集：40 单跳 + 10 版本 + 10 不可答。标注方式为「从条款反向生成问题」——
取一条条款让模型写出只能靠它回答的问题，gold 即该条款，标注由构造保证。
多家公司共有的模板条款会被剔除，避免 gold 不唯一。

```bash
python eval/build_dataset.py   # 生成评测集
python eval/run_eval.py        # 检索消融
python eval/run_e2e.py         # 端到端（抽样 10 条）
```

报告见 [eval/report.md](eval/report.md) 与 [eval/report_e2e.md](eval/report_e2e.md)。

值得注意的一点：版本题召回率为 1.000，因为题面明说了「第 X 条」，精确通道直接命中。
这组题检验的是版本过滤是否正确，而非语义检索能力——指标设计必须说清楚在测什么。

## 目录结构

```
src/policy_agent/
├─ config.py            路径、采集参数、模型配置
├─ embedding.py         向量化客户端
├─ llm.py               对话模型：补全 / 流式 / 结构化 JSON
├─ rerank.py            重排客户端（Cohere 与 DashScope 两种报文风格）
├─ models.py            三个模型的懒加载入口
├─ ingest/              采集与解析（cninfo / catalog / crawl / parse）
├─ index/documents.py   文档树 → 检索单元
├─ retrieve/            types / exact / bm25 / fuse / search / milvus_store
├─ agent/               state / tools / nodes / prompts / graph
├─ verify/              跨文档冲突检测（预留）
└─ api/app.py           FastAPI：SSE 流式问答 + 条款截图
web/index.html          单页前端（步骤流 + 引用点击看原文）
scripts/                 采集、解析、建索引、自检、问答
eval/                    评测集与两个评测脚本
docs/DEPLOY.md           部署与内网穿透说明
```

## 部署

```bash
docker compose up -d --build
docker compose logs -f tunnel    # 取 https://xxxx.trycloudflare.com
```

镜像只含代码，语料与向量库通过 volume 挂载。`docker-compose.yml` 内置 Cloudflare
快速隧道，无需公网 IP 与域名即可对外访问；公网暴露时设置 `POLICY_AGENT_TOKEN`，
前端以 `?token=xxx` 打开。ARM 单板机注意事项与其他穿透方案见 [docs/DEPLOY.md](docs/DEPLOY.md)。

## 测试

```bash
python -m pytest -q    # 74 个
ruff check src scripts eval tests
```

## 已知限制

- 语料仅 5 家公司、56 份制度，覆盖公司治理与信息披露，不含人事、财务报销等内部制度。
- 跨文档冲突目前由生成阶段自然发现，`verify/` 模块尚未实现独立的冲突检测规则。
- 端到端单次问答平均 28 秒，交互体验依赖 SSE 流式输出；检索侧仍有优化空间。
- 评测集由模型生成问题，与人工标注相比覆盖面有限。

## 数据说明

所有文档来自巨潮资讯网公开发布的上市公司公告，仅用于技术研究与演示。
`corpus/manifest.csv` 记录每份文档的来源地址与 md5；PDF 与中间产物不入库，
可由 `scripts/collect_corpus.py` 重新获取。
