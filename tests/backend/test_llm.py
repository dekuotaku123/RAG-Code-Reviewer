import pytest
import httpx
from backend import llm, config

@pytest.mark.asyncio
async def test_health_success(monkeypatch):
    class MockResponse:
        status_code = 200
        def json(self):
            return {"models": [{"name": "llama3"}, {"name": "nomic-embed-text"}]}
        def raise_for_status(self):
            pass

    class MockClient:
        def __init__(self, *args, **kwargs):
            pass
        async __aenter__(self):
            return self
        async __aexit__(self, exc_type, exc_val, exc_tb):
            pass
        async def get(self, url):
            return MockResponse()

    monkeypatch.setattr(httpx, "AsyncClient", MockClient)
    res = await llm.health()
    assert res["ok"] is True
    assert res["models"] == ["llama3", "nomic-embed-text"]

@pytest.mark.asyncio
async def test_health_failure(monkeypatch):
    class MockClient:
        def __init__(self, *args, **kwargs):
            pass
        async __aenter__(self):
            return self
        async __aexit__(self, exc_type, exc_val, exc_tb):
            pass
        async def get(self, url):
            raise RuntimeError("Connection refused")

    monkeypatch.setattr(httpx, "AsyncClient", MockClient)
    res = await llm.health()
    assert res["ok"] is False
    assert res["models"] == []
    assert "Connection refused" in res["error"]

@pytest.mark.asyncio
async def test_stream_chat_success(monkeypatch):
    lines = [
        b'{"message": {"thinking": "analyzing code"}}',
        b'{"message": {"content": "hello"}}',
        b'{"done": true}'
    ]

    class MockStreamResponse:
        status_code = 200
        async def aiter_lines(self):
            for l in lines:
                yield l.decode()
        async def aread(self):
            return b""

    class MockStreamCtx:
        def __init__(self, *args, **kwargs):
            pass
        async __aenter__(self):
            return MockStreamResponse()
        async __aexit__(self, exc_type, exc_val, exc_tb):
            pass

    class MockAsyncClient:
        def __init__(self, *args, **kwargs):
            pass
        async __aenter__(self):
            return self
        async __aexit__(self, exc_type, exc_val, exc_tb):
            pass
        def stream(self, method, url, json):
            return MockStreamCtx()

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)
    chunks = []
    async for kind, text in llm.stream_chat([{"role": "user", "content": "hi"}]):
        chunks.append((kind, text))

    assert ("thinking", "analyzing code") in chunks
    assert ("token", "hello") in chunks

def test_embed_sync(monkeypatch):
    class MockClientSync:
        def __init__(self, *args, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc_val, exc_tb):
            pass
        def post(self, url, json):
            class R:
                status_code = 200
                def json(self):
                    return {"embeddings": [[0.1, 0.2]]}
                def raise_for_status(self):
                    pass
            return R()

    monkeypatch.setattr(httpx, "Client", MockClientSync)
    embeddings = llm.embed_sync(["test"], "nomic-embed-text")
    assert embeddings == [[0.1, 0.2]]

def test_embedding_available(monkeypatch):
    monkeypatch.setattr(llm, "embed_sync", lambda texts, model: [[0.1]])
    assert llm.embedding_available("model-x") is True
    assert llm.embedding_available("") is False

    def raise_err(texts, model):
        raise RuntimeError("fail")
    monkeypatch.setattr(llm, "embed_sync", raise_err)
    assert llm.embedding_available("model-x") is False
