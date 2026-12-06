# 基础镜像可用 --build-arg 覆盖，便于在无法直连 docker.io 的环境使用镜像源：
#   docker build --build-arg BASE_IMAGE=docker.m.daocloud.io/library/python:3.11-slim .
ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    POLICY_AGENT_HOME=/app

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY web ./web
COPY scripts ./scripts

# 数据目录通过 volume 挂载：/app/corpus 与 /app/vector
RUN mkdir -p /app/corpus /app/vector

EXPOSE 8100

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8100/api/stats || exit 1

CMD ["uvicorn", "policy_agent.api.app:app", "--host", "0.0.0.0", "--port", "8100"]
