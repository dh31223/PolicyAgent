import json

import httpx
import pytest

from policy_agent.llm import ChatModel
from policy_agent.rerank import RerankClient, _join_url
from policy_agent.retrieve.types import Hit


# ---------------- LLM（假客户端） ----------------

class _Usage:
    prompt_tokens = 10
    completion_tokens = 5


class _Msg:
    def __init__(self, content):
        self.content = content


class _Choice:
    def __init__(self, content):
        self.message = _Msg(content)
        self.delta = _Msg(content)


class _Resp:
    def __init__(self, content):
        self.choices = [_Choice(content)]
        self.usage = _Usage()


class _Completions:
    def __init__(self, content, chunks=None):
        self.content = content
        self.chunks = chunks or []
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("stream"):
            return [_Resp(c) for c in self.chunks]
        return _Resp(self.content)


class _Chat:
    def __init__(self, content, chunks=None):
        self.completions = _Completions(content, chunks)


class FakeOpenAI:
    def __init__(self, content="ok", chunks=None):
        self.chat = _Chat(content, chunks)


def _llm(content="ok", chunks=None) -> ChatModel:
    m = ChatModel(model="fake", api_key="k", base_url=None)
    m._client = FakeOpenAI(content, chunks)
    return m


def test_complete_returns_text_and_tracks_usage():
    m = _llm("收到")
    assert m.complete("hi") == "收到"
    assert m.last_usage == {"prompt": 10, "completion": 5}


def test_json_mode_sets_response_format():
    m = _llm('{"answer": 1}')
    assert m.json("hi") == {"answer": 1}
    assert m._client.chat.completions.calls[0]["response_format"] == {"type": "json_object"}


def test_bad_json_raises():
    m = _llm("这不是 JSON")
    with pytest.raises(ValueError, match="合法 JSON"):
        m.json("hi")


def test_stream_concatenates():
    m = _llm(chunks=["对", "外", "担保"])
    assert "".join(m.stream("hi")) == "对外担保"


def test_missing_model_name():
    with pytest.raises(ValueError, match="CHAT_MODEL"):
        ChatModel(model="", api_key="k")


# ---------------- Rerank ----------------

def _hits(n: int) -> list[tuple[Hit, str]]:
    return [(Hit(f"c{i}", 1.0, "bm25", i + 1), f"文档{i}") for i in range(n)]


def _client(handler) -> RerankClient:
    transport = httpx.MockTransport(handler)
    return RerankClient(model="fake", api_key="k", base_url="https://api.x.cn/v1",
                        http_client=httpx.Client(transport=transport))


def test_join_url_handles_v1_variants():
    assert _join_url("https://a.cn/v1", "/v1/rerank") == "https://a.cn/v1/rerank"
    assert _join_url("https://a.cn/v1", "/rerank") == "https://a.cn/v1/rerank"
    assert _join_url("https://a.cn", "/v1/rerank") == "https://a.cn/v1/rerank"
    assert _join_url("https://a.cn/v1/rerank", "/v1/rerank") == "https://a.cn/v1/rerank"


def test_full_endpoint_is_not_suffixed():
    # 百炼的 RERANK_BASE_URL 本身就是完整端点，再拼路径就是 400
    url = "https://x.cn/api/v1/services/rerank/text-rerank/text-rerank"
    assert _join_url(url, "/v1/rerank") == url


def test_dashscope_style_payload_and_nested_response():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"output": {"results": [
            {"index": 1, "relevance_score": 0.9},
            {"index": 0, "relevance_score": 0.1}]}})

    c = RerankClient(
        model="m", api_key="k",
        base_url="https://x.cn/api/v1/services/rerank/text-rerank/text-rerank",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)))

    out = c("对外担保", _hits(2), top_k=2)
    assert c.style == "dashscope"
    assert captured["body"]["input"] == {"query": "对外担保", "documents": ["文档0", "文档1"]}
    assert captured["body"]["parameters"]["top_n"] == 2
    assert [h.chunk_id for h in out] == ["c1", "c0"]


def test_rerank_reorders_and_ranks():
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        n = len(payload["documents"])
        # 故意把后面的文档打高分
        return httpx.Response(200, json={"results": [
            {"index": i, "relevance_score": float(i)} for i in range(n)]})

    out = _client(handler)("查询", _hits(3), top_k=2)
    assert [h.chunk_id for h in out] == ["c2", "c1"]
    assert out[0].source == "rerank" and out[0].rank == 1


def test_rerank_falls_back_to_original_order_on_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    out = _client(handler)("查询", _hits(3), top_k=2)
    assert [h.chunk_id for h in out] == ["c0", "c1"]     # 原顺序，不丢候选


def test_rerank_empty_candidates():
    assert _client(lambda r: httpx.Response(200, json={}))("q", [], top_k=3) == []


def test_rerank_url_is_built():
    c = RerankClient(model="fake", api_key="k", base_url="https://api.x.cn/v1",
                     path="/v1/rerank",
                     http_client=httpx.Client(transport=httpx.MockTransport(
                         lambda r: httpx.Response(200, json={}))))
    assert c.url == "https://api.x.cn/v1/rerank"
