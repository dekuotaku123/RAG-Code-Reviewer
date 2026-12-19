"""Thin client for the local Ollama server."""
import json
from collections.abc import AsyncIterator

import httpx

from . import config


async def health() -> dict:
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            r = await client.get(f"{config.OLLAMA_URL}/api/tags")
            r.raise_for_status()
            models = [m["name"] for m in r.json().get("models", [])]
        return {"ok": True, "models": models}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "models": [], "error": str(exc)}


async def stream_chat(
    messages: list[dict], model: str | None = None, think: bool = False, temperature: float = 0.2
) -> AsyncIterator[tuple[str, str]]:
    """Yield ("thinking" | "token", text) pieces from Ollama's streaming chat API."""
    payload = {
        "model": model or config.LLM_MODEL,
        "messages": messages,
        "stream": True,
        "think": think,
        "options": {"temperature": temperature, "num_ctx": config.NUM_CTX},
    }
    async with httpx.AsyncClient(timeout=httpx.Timeout(600, connect=10)) as client:
        for attempt in range(2):
            async with client.stream("POST", f"{config.OLLAMA_URL}/api/chat", json=payload) as r:
                if r.status_code >= 400:
                    body = (await r.aread()).decode(errors="replace")
                    # Models without thinking support reject the "think" field: retry without it.
                    if attempt == 0 and "think" in body.lower():
                        payload.pop("think", None)
                        continue
                    raise RuntimeError(f"Ollama error {r.status_code}: {body[:300]}")
                async for line in r.aiter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise RuntimeError(data["error"])
                    msg = data.get("message") or {}
                    if msg.get("thinking"):
                        yield "thinking", msg["thinking"]
                    if msg.get("content"):
                        yield "token", msg["content"]
                    if data.get("done"):
                        return
                return


def embed_sync(texts: list[str], model: str) -> list[list[float]]:
    with httpx.Client(timeout=120) as client:
        r = client.post(f"{config.OLLAMA_URL}/api/embed", json={"model": model, "input": texts})
        r.raise_for_status()
        return r.json()["embeddings"]


def embedding_available(model: str) -> bool:
    if not model:
        return False
    try:
        embed_sync(["ping"], model)
        return True
    except Exception:  # noqa: BLE001
        return False
