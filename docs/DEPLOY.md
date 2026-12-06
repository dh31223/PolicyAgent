# 部署说明

## 一、准备数据

镜像不含语料与向量库，需要随项目一起拷到目标机器：

```
corpus/chunks.jsonl      # 检索单元（8 MB）
corpus/manifest.csv      # 语料元数据
vector/policy.db         # Milvus 本地库（50 MB 左右）
.env                     # 模型密钥
```

在开发机上确认这三样都存在后再打包：

```powershell
scp -r corpus/chunks.jsonl corpus/manifest.csv vector .env user@board:/opt/policy-agent/
# 代码另传一份，或用 git clone
```

## 二、启动

```bash
cd /opt/policy-agent
docker compose up -d --build
docker compose ps
```

首次构建约 2–4 分钟（装 pymupdf / pymilvus / langgraph / fastapi）。

**如果拉不到基础镜像**（国内网络常见），换镜像源构建：

```bash
BASE_IMAGE=docker.m.daocloud.io/library/python:3.11-slim docker compose build
docker compose up -d
```

启动后服务监听 `8100`，健康检查打的是 `/api/stats`。

> `.env` 里的值如果用了引号（`KEY="sk-..."`），`docker --env-file` 不会剥离，
> 代码里已统一做了去引号处理，两种加载方式都可以正常使用。

## 三、外部访问（不需要公网 IP）

`docker-compose.yml` 里带了一个 `cloudflared` 服务，用的是 **Cloudflare 快速隧道**：
不申请公网 IP、不买域名、不注册账号，容器启动即得到一条临时 HTTPS 地址。

```bash
docker compose logs -f tunnel
# 找这一行：https://random-words-1234.trycloudflare.com
```

把这个地址发给别人即可访问。注意：

- 地址是临时的，容器重启会变；
- 流量经过 Cloudflare 边缘节点，适合演示，不适合长期生产；
- 如果要固定域名，改用命名隧道（需要 Cloudflare 账号 + 一个托管在 CF 的域名）。

### 其他方案对比

| 方案 | 需要公网 IP | 需要账号/域名 | 特点 |
|---|---|---|---|
| **Cloudflare 快速隧道** | 否 | 否 | 一条命令可用，地址临时 |
| Tailscale | 否 | 是 | 私有网络，只有自己设备能访问 |
| ngrok | 否 | 是 | 免费版有连接数限制和随机域名 |
| frp | 需要一台有公网 IP 的 VPS | — | 自控程度高，但要维护服务器 |

## 四、安全

公网暴露时**务必**设置访问令牌，否则任何人都能用你的模型额度：

```bash
# .env 里加一行
POLICY_AGENT_TOKEN=换成随机字符串
docker compose up -d
```

设置后前端要用带 token 的地址打开：

```
https://xxxx.trycloudflare.com/?token=你的令牌
```

`/api/*` 与 `/ask/*` 会校验 `?token=` 或 `X-Token` 头，不匹配返回 401。

## 五、在 ARM 单板机上要注意

`milvus-lite` 的预编译二进制对 arm64 支持不完整。如果启动日志出现
`Milvus 不可用，退化为 exact + BM25 检索`，说明向量库没起来：

- 服务仍可用，只是少了稠密召回（评测里 Recall@5 会从 0.88 掉到 0.76 左右）；
- 想在 ARM 上保留稠密检索，可以改用 Qdrant（有 arm64 镜像）或自建 Milvus 集群，
  只需替换 `retrieve/milvus_store.py` 的实现，`VectorStore` 协议不变。

另外，`vector/policy.db` 是**在开发机上生成的**，其向量由当时的 embedding 模型产生。
目标机器如果换了模型或维度，需要重建：

```bash
docker compose run --rm app python scripts/build_index.py --rebuild
```

## 六、常用运维

```bash
docker compose logs -f app      # 看日志
docker compose restart app      # 重启
docker compose down             # 停止
docker compose up -d --build    # 改代码后重建
```
