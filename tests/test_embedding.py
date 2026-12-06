import pytest

from policy_agent.embedding import Embedder


class _Item:
    def __init__(self, index: int, embedding: list[float]):
        self.index = index
        self.embedding = embedding


class _Resp:
    def __init__(self, data):
        self.data = data


class FakeEmbeddings:
    """假的 embeddings 端点：可控延迟/失败/维度。"""

    def __init__(self, dim: int = 4, fail_times: int = 0, reverse: bool = True):
        self.dim = dim
        self.fail_times = fail_times
        self.reverse = reverse
        self.calls = 0

    def create(self, model: str, input: list[str]):
        self.calls += 1
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("rate limited")
        data = [_Item(i, [float(i)] * self.dim) for i in range(len(input))]
        return _Resp(list(reversed(data)) if self.reverse else data)


class FakeClient:
    def __init__(self, **kw):
        self.embeddings = FakeEmbeddings(**kw)


def _embedder(**fake) -> Embedder:
    e = Embedder(model="fake", api_key="k", base_url=None, expected_dim=None)
    e._client = FakeClient(**fake)
    return e


def test_encode_preserves_order_even_if_server_returns_shuffled():
    e = _embedder(dim=4, reverse=True)
    vecs = e.encode(["a", "b", "c"])
    assert [v[0] for v in vecs] == [0.0, 1.0, 2.0]


def test_batching_splits_requests():
    e = _embedder(dim=4)
    e.batch_size = 2
    vecs = e.encode(["a", "b", "c", "d", "e"])
    assert len(vecs) == 5
    assert e._client.embeddings.calls == 3      # 2 + 2 + 1


def test_retry_then_success():
    e = _embedder(dim=4, fail_times=1)
    assert len(e.encode(["x"])) == 1


def test_dim_mismatch_raises_with_actionable_message():
    e = Embedder(model="fake", api_key="k", base_url=None, expected_dim=8)
    e._client = FakeClient(dim=4)
    with pytest.raises(ValueError, match="EMBED_DIM"):
        e.encode(["x"])


def test_empty_input():
    assert _embedder().encode([]) == []


def test_missing_model_name():
    with pytest.raises(ValueError, match="EMBED_MODEL"):
        Embedder(model="", api_key="k")


def test_auto_splits_when_server_rejects_large_batch():
    """服务端批量上限比配置小时，自动对半拆（实测百炼 embedding 上限 20）。"""

    class LimitedEmbeddings:
        def __init__(self, limit: int = 4):
            self.limit = limit
            self.calls: list[int] = []

        def create(self, model: str, input: list[str]):
            self.calls.append(len(input))
            if len(input) > self.limit:
                raise RuntimeError("batch size is invalid, it should not be larger than 4")
            return _Resp([_Item(i, [float(i)] * 4) for i in range(len(input))])

    class LimitedClient:
        def __init__(self):
            self.embeddings = LimitedEmbeddings(4)

    e = _embedder(dim=4)
    e._client = LimitedClient()
    e.batch_size = 16                      # 故意大于服务端上限
    vecs = e.encode([f"t{i}" for i in range(16)])

    assert len(vecs) == 16
    assert max(e._client.embeddings.calls) > 4      # 确实拆过
