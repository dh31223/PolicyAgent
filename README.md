# PolicyAgent — 企业制度知识库 Agent

面向董办 / 法务 / 合规的制度问答 Agent：按「文件-章-条-页」给出可核验引用，区分制度的历史版本，
在跨文档规定冲突时主动提示而不是硬答。

语料是 5 家 A 股上市公司的**真实披露文件**，不是自己编的笔记。

---

## 当前进度

| 阶段 | 状态 |
|---|---|
| Phase 0 · 语料采集 | ✅ 57 份 / 20.9 MB / 5380 条 |
| Phase 1 · 解析（PDF → bbox 文档树） | ✅ 5002 条条款，仅 3 处原文跳号 |
| Phase 1.5 · 检索单元（文档树 → Document） | ✅ 5002 条款 → 5090 单元，自检 0 问题 |
| Phase 2 · 索引与检索 | 🟡 精确 / BM25 / RRF / 编排完成；稠密向量已入库 5090 条，search 待实现 |
| Phase 2.5 · 评测 | ✅ 60 条评测集 + 检索消融 + 端到端 |
| Phase 3 · Agent 循环 | ✅ LangGraph 工作流 + 手写 ReAct 内核，74 个测试 |
| Phase 4 · 服务与前端 | ✅ FastAPI + SSE 流式 + 单页前端（条款原文截图） |

---

## 语料

5 家公司，每家 10–12 份制度文件，含章程 3 个历史版本。

| 公司 | 代码 | 文档数 | 条款数 |
|---|---|---|---|
| 晋西车轴 | 600495 | 11 | 1439 |
| 宝色股份 | 300402 | 12 | 1070 |
| 晓鸣股份 | 300967 | 12 | 1020 |
| 特锐德 | 300001 | 12 | 973 |
| 竞业达 | 003005 | 10 | 878 |

`corpus/manifest.csv` 记录每份文档的公司、类型、版本、公告日、页数、条款数、
md5、原始 PDF 地址。**PDF 不入 git**，靠 manifest + 采集脚本复现。

---

## 解析（Phase 1）

`scripts/parse_corpus.py` 把每份 PDF 解析成 `corpus/parsed/*.json`：

```json
{
  "node_id": "C37",
  "no": 37,
  "label": "第三十七条",
  "chapter": 4,
  "section": null,
  "text": "董事、高级管理人员违反法律、行政法规或者本章程的规定……",
  "pages": [11],
  "rects": [{"page": 11, "bbox": [95.3, 516.0, 500.0, 551.4]}],
  "items": []
}
```

三个来自真实版面的处理决定：

1. **fragment 先拼回"视觉行"**——`第一条` 和它的正文常被切成两个 fragment（x 不同、y 相同），
   而别的条款又是整行内联。按 y 分组、按 x 排序拼起来，两种排版走同一条路径。
2. **目录按页跳过**——靠点线（`......`）密度识别，而不是"猜前两页"。
3. **条号只接受相邻编号**（`last < no <= last+3`）——正文里 `第一百一十三条` 这类引用
   恰好行首时会伪装成新条款，接受它会让 `last_no` 跳到 113，后面全被丢掉。

### 解析质量

| 指标 | 结果 |
|---|---|
| 总页数 | 1274 |
| 抽出条款 | 5002 |
| 缺号文件 | 3 / 56（各缺 1 条） |
| 空条款 | 0 |
| 跨页条款 | 约 1/3 |
| 原文编号错误 | 1 处（晓鸣股份《股东会议事规则》有两个"第九条"） |

3 处缺号已逐一核对原文：`第十六条`、`第三十六条` 等在公司自己的 PDF 里**确实不存在**
（内容并入上一条），属于原始文档缺陷，不是解析丢失。

---

## 文档树 → Document（Phase 1.5）

树不是直接向量化的对象。中间还差一步：**按结构切分 + 拼检索上下文**。

```
索引单元 = 条款（不是固定 600 字窗口）
```

| 处理 | 数量 | 说明 |
|---|---|---|
| 一条一单元 | 5002 | 中位长度 99 字，均值 148 |
| 长条款二次切 | 64 条 → 152 段 | > 800 字按"项"或句子切，`parent_id` 指回原条款 |
| ref_only | 182 | < 20 字，多为"见第X条"，靠引用图补全 |

产物 `corpus/chunks.jsonl`（5090 行，8.3 MB），每行 `{chunk_id, content, metadata}`。

自检四项，全过：**不丢字**（切分后拼接 == 原文）、**全覆盖**（每个条款至少一个单元）、
**不超长**（最长 800）、**主键唯一**（`C43#p1` / `C43#p2`）。

自检真抓到过两个 bug：
- 单个"项"本身超长时装箱救不了，产出过 3 个 1021–1031 字的单元 → 加了强制降级切分
- "节"的编号每章重新从第一节开始，用 `no` 做键会被后章节覆盖
  （`第四章 > 第二节 解散和清算` 这种串章）→ 改成 `(章号, 节号)` 联合定位

embedding 前的文本带上下文前缀（中位 41 字）：

```
竞业达《关联交易管理制度》（2025-10）第一章 总则
为了规范北京竞业达数码科技股份有限公司（以下简称"公司"）的关联交易……
```

没有这个前缀，不同文件里的"第三十七条"在向量空间里无法区分。

---

## Agent 工作流（Phase 3）

```
START → parse_query → agent ─┬─► generate → verify ─┬─► END（通过）
                              │                      ├─► repair ─► generate（最多 1 次）
                              └─► refuse             ├─► warn ─► END（带警告）
                                                     └─► refuse ─► END
```

**外层用 LangGraph**（步骤可追踪、可断点、可流式），**内层 ReAct 循环手写**
（预算、工具去重、证据池都要插手，封进 `create_react_agent` 就讲不出来了）。

### 状态设计

区分 `evidence`（查到过什么）和 `citations`（实际用了什么）。模型只能引用证据池里的
`[E1]` 编号，校验时按编号回查原文——这样"引用是否支撑结论"才能程序化验证，
而不是让模型自己声称"我引用了"。

### 三种结局

| 状态 | 触发条件 |
|---|---|
| `answered` | 校验通过 |
| `answered_with_warnings` | 修补一次仍未过，但已有引用 → 返回结论 + 列出未核准处 |
| `refused` | 没有证据，或修补后连引用都拿不出来 |

### 实测

```
python scripts/ask.py "宝色股份对外担保须经股东大会审议的情形有哪些"
→ answered｜40.2s｜3 步｜7 次工具｜18 条证据｜9 条引用
```

答案除了列出 8 类情形，还主动指出 2021 版制度与 2025 版章程在"总额口径"和
"2/3 表决对应条款"上不一致。

## 评测（Phase 2.5）

评测集 60 条：**40 单跳 + 10 版本 + 10 不可答**。

标注方式是"从条款反向生成问题"——拿一条条款让模型写一个只能靠它回答的问题，
gold 就是这条条款。标注由构造保证，不需要人工核对。

### 检索消融

| 方案 | 单跳 Recall@5 | 版本 Recall@5 | 总体 Recall@5 | 总体 MRR | 平均延迟 |
|---|---|---|---|---|---|
| dense | 0.725 | 1.000 | 0.780 | 0.629 | 150 ms |
| keyword（精确+BM25） | 0.700 | 1.000 | 0.760 | 0.607 | 27 ms |
| hybrid（+稠密，RRF） | 0.825 | 1.000 | 0.860 | 0.657 | 138 ms |
| **hybrid + rerank** | **0.850** | 1.000 | **0.880** | **0.680** | 303 ms |

三个结论：

- **混合比任一单路高 8–10 个点**（0.76/0.78 → 0.86），说明两条通道确实互补
- **rerank 再加 2 个点**，代价是延迟翻倍（138 → 303 ms）
- 版本题全是 1.000，因为问题里明说了"第 X 条"，精确通道直接命中——
  这组题测的是"版本过滤对不对"，不是"语义检索强不强"

### 端到端（10 条抽样）

| 指标 | 结果 |
|---|---|
| 单跳·引用命中 | 5/5 |
| 版本·引用命中 | 2/2 |
| 不可答·正确拒答 | 3/3 |
| 平均耗时 | 28.4 s |
| 平均工具调用 | 6.0 |

其中 2 条落在 `answered_with_warnings`（校验未完全通过但带警告返回），说明校验层确实在起作用。

**评测本身也会骗人**：不可答题最初只认 `status == refused`，于是把
"带引用地声明无法确定"判成错误——而那其实是有依据的正确答案。指标改成
"状态是拒答 **或** 答案文本声明无法确定" 之后才是 3/3。

复现：

```powershell
python eval/build_dataset.py     # 生成 60 条（调 LLM，约 30s）
python eval/run_eval.py          # 检索消融
python eval/run_e2e.py           # 端到端（10 条抽样，约 5 分钟）
```

## Web 服务（Phase 4）

```powershell
uvicorn policy_agent.api.app:app --port 8100
# 浏览器打开 http://127.0.0.1:8100
```

| 端点 | 用途 |
|---|---|
| `GET /ask/stream?q=…` | SSE 事件流：节点进度 → 最终答案 |
| `POST /api/ask` | 非流式，返回完整结果 |
| `GET /api/snippet?clause_id=…` | 条款在 PDF 上的区域截图（引用点击后展示） |
| `GET /api/stats` | 语料规模 |

前端实时显示工作流走到哪一步（解析 → 检索 → 生成 → 校验），
每个引用 chip 和答案里的 `[E1]` 都能点开原文截图——`rects` 从解析阶段就存好了，这里直接渲染。

实测事件流：

```
[node] parse_query  公司=宝色股份
[node] agent        证据 9 条，3 步，9 次工具
[node] generate     681 字，5 条引用
[node] verify       通过
[final] status=answered 引用=5 步=3
```

## Docker 部署

```bash
docker compose up -d --build
docker compose logs -f tunnel     # 取 https://xxxx.trycloudflare.com
```

镜像只包含代码，语料与向量库通过 volume 挂载（`corpus/`、`vector/`）。
`docker-compose.yml` 内置 **Cloudflare 快速隧道**，无需公网 IP 与域名即可对外访问；
公网暴露时请设置 `POLICY_AGENT_TOKEN`，前端以 `?token=xxx` 打开。

完整步骤、ARM 单板机注意事项、其他内网穿透方案对比见 [docs/DEPLOY.md](docs/DEPLOY.md)。

## 环境

用 conda 环境 `langchain`（Python 3.11.18），依赖已齐：

```powershell
conda activate langchain
```

不要用系统 base 的 Python 3.14：pymilvus / milvus-lite 没有对应 wheel。

---

## 目录结构

```
Agent/
├─ src/policy_agent/
│  ├─ config.py            路径、采集参数、模型配置（兼容新旧环境变量名）
│  ├─ embedding.py         向量化客户端（入库与查询共用同一个实例）
│  ├─ llm.py               对话模型：补全 / 流式 / 结构化 JSON
│  ├─ rerank.py            重排接口（Cohere 与 DashScope 两种报文风格）
│  ├─ models.py            三个模型的懒加载单例入口
│  ├─ ingest/
│  │  ├─ cninfo.py         巨潮客户端（标准库，限速+重试+PDF 魔数校验）
│  │  ├─ catalog.py        目标公司、文档类型、标题分类
│  │  ├─ crawl.py          采集编排：分类 → 选版本 → 下载 → manifest
│  │  └─ parse.py          PDF → 章/节/条/项 + 页码 + bbox
│  ├─ index/
│  │  └─ documents.py      文档树 → 检索单元（Document）
│  ├─ retrieve/
│  │  ├─ types.py          Hit / Filters / VectorStore 协议（Milvus 侧只需实现这个）
│  │  ├─ exact.py          条款号精确通道（编号是标识符，不走向量）
│  │  ├─ bm25.py           中文 BM25（jieba 分词 + 查询侧词性过滤）
│  │  ├─ fuse.py           RRF 融合
│  │  ├─ search.py         编排：三路召回 → RRF → 重排 → 父块回填
│  │  └─ milvus_store.py   ⬜ 由你实现（契约与要点已写在文件头）
│  ├─ agent/               工作流与工具
│  │  ├─ state.py          Evidence / Citation / AgentState
│  │  ├─ tools.py          search_docs / open_clause / list_documents
│  │  ├─ nodes.py          解析、生成、校验、修补、警告、拒答
│  │  ├─ prompts.py        三个 prompt
│  │  └─ graph.py          LangGraph 组图 + 手写 ReAct 循环
│  ├─ verify/              跨文档冲突检测（待实现）
│  └─ api/
│     └─ app.py            FastAPI：SSE 流式问答 + 条款截图
├─ web/
│  └─ index.html           单页前端（步骤流 + 引用点击看原文）
├─ scripts/
│  ├─ collect_corpus.py    采集语料
│  ├─ parse_corpus.py      批量解析 + 体检报告
│  ├─ build_chunks.py      切割 + 自检 → chunks.jsonl
│  ├─ build_index.py       写入 Milvus（5090 条，约 3 分钟）
│  ├─ check_models.py      三个模型的连通性自检
│  ├─ ask.py               问一个问题，走完整条工作流
│  └─ search_demo.py       检索演示（精确 + BM25）
├─ corpus/{raw,parsed}/    PDF 与结构化 JSON（不入 git）
├─ corpus/chunks.jsonl     检索单元（不入 git）
├─ tests/
└─ pyproject.toml
```

---

## 复现

```powershell
conda activate langchain
python scripts/collect_corpus.py --dry-run   # 只打印会抓哪些
python scripts/collect_corpus.py             # 57 份，约 194 次请求
python scripts/parse_corpus.py               # → corpus/parsed/*.json + _report.md
python scripts/build_chunks.py               # → corpus/chunks.jsonl + _chunks.md
python scripts/search_demo.py "对外担保 审批权限" --company 特锐德
python -m pytest -q                          # 25 个测试
```

---

## 下一步（W2）

建索引：条款号精确通道（正则/倒排，不走向量）+ jieba BM25 + dense 向量，
元数据过滤（公司/文件类型/版本/生效日期）下推到召回层。
