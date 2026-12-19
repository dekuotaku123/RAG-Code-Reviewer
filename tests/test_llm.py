import pytest
import httpx
from unittest.mock import AsyncMock, MagicMock, patch
from backend import llm, config


@pytest.mark.asyncio
async def test_health_success():
    mock_response = MagicMock()
    mock_response.json.return_value = {"models": [{"name": "llama3"}]}
    mock_response.raise_for_status = MagicMock()

    async def mock_get(*args, **kwargs):
        return mock_response

    with patch("httpx.AsyncClient.get", new=mock_get):
        res = await llm.health()
        assert res == {"ok": True, "models": ["llama3"]}


@pytest.mark.asyncio
async def test_health_failure():
    async def mock_get(*args, **kwargs):
        raise httpx.RequestError("connection failed")

    with patch("httpx.AsyncClient.get", new=mock_get):
        res = await llm.health()
        assert res["ok"] is False
        assert res["models"] == []
        assert "connection failed" in res["error"]


@pytest.mark.asyncio
async def test_stream_chat_success():
    lines = [
        b'{"message": {"thinking": "pondering..."}}',
        b'{"message": {"content": "hello"}}',
        b'{"done": true}'
    ]

    mock_response = MagicMock()
    mock_response.status_code = 200
    async def mock_aiter_lines():
        for l in lines:
            yield l.decode()
    mock_response.aiter_lines = mock_aiter_lines

    class DummyStreamContext:
        async def __aenter__(self):
            return mock_response
        async def __aexit__(self, exc_type, exc_val, exc_tb):
            pass

    with patch("httpx.AsyncClient.stream", return_value=DummyStreamContext()):
        results = []
        async for kind, text in llm.stream_chat([{"role": "user", "content": "hi"}], model="llama3"):
            results.append((kind, text))
        assert results == [("thinking", "pondering..."), ("token", "hello")]


@pytest.mark.asyncio
async def test_stream_chat_retry_on_think():
    mock_response_err = MagicMock()
    mock_response_err.status_code = 400
    mock_response_err.aread = AsyncMock(return_value=b"think field not supported")

    mock_response_ok = MagicMock()
    mock_response_ok.status_code = 200
    async def mock_aiter_lines():
        yield '{"message": {"content": "ok"}, "done": true}'
    mock_response_ok.aiter_lines = mock_aiter_lines

    responses = [mock_response_err, mock_response_ok]

    class DummyStreamContext:
        def __init__(self):
            self.resp = responses.pop(0)
        async def __aenter__(self):
            return self.resp
        async def __aexit__(self, exc_type, exc_val, exc_tb):
            pass

    with patch("httpx.AsyncClient.stream", side_effect=lambda *a, **kw: DummyStreamContext()):
        results = []
        async for kind, text in llm.stream_chat([{"role": "user", "content": "hi"}], model="llama3", think=True):
            results.append((kind, text))
        assert results == [("token", "ok")]


@pytest.mark.asyncio
async def test_stream_chat_runtime_error_status():
    mock_response = MagicMock()
    mock_response.status_code = 500
    mock_response.aread = AsyncMock(return_value=b"Internal Server Error")

    class DummyStreamContext:
        async def __aenter__(self):
            return mock_response
        async def __aexit__(self, exc_type, exc_val, exc_tb):
            pass

    with patch("httpx.AsyncClient.stream", return_value=DummyStreamContext()):
        with pytest.raises(RuntimeError, match="Ollama error 500")):
            async for _ in llm.stream_chat([{"role": "user", "content": "hi"}], model="llama3"):
                pass


@pytest.mark.asyncio
async def test_stream_chat_json_error_field():
    mock_response = MagicMock()
    mock_response.status_code = 200
    async def mock_aiter_lines():
        yield '{"error": "model unloaded"}'
    mock_response.aiter_lines = mock_aiter_lines

    class DummyStreamContext:
        async def __aenter__(self):
            return mock_response
        async def __aexit__(self, exc_type, exc_val, exc_tb):
            pass

    with patch("httpx.AsyncClient.stream", return_value=DummyStreamContext()):
        with pytest.raises(RuntimeError, match="model unloaded"):
            async for _ in llm.stream_chat([{"role": "user", "content": "hi"}], model="llama3"):
                pass


def test_embed_sync():
    mock_response = MagicMock()
    mock_response.json.return_value = {"embeddings": [[0.1, 0.2]]}
    mock_response.raise_for_status = MagicMock()

    with patch("httpx.Client.post", return_value=mock_response):
        res = llm.embed_sync(["hello"], model="embed-model")
        assert res == [[0.1, 0.2]]


def test_embedding_available():
    with patch("backend.llm.embed_sync", return_value=[[0.1]]):
        assert llm.embedding_available("embed-model") is True

    assert llm.embedding_available("") is False

    with patch("backend.llm.embed_sync", side_effect=Exception("fail")):
        assert llm.embedding_available("embed-model") is False
