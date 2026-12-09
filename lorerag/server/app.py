"""Async FastAPI OpenAI-compatible backend for SillyTavern with Qdrant Lore-RAG."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from lorerag import llm
from lorerag.graph.pipeline import extract_entities_from_text
from lorerag.rag.store import LoreEntry, LoreStore


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = llm.DEFAULT_MODEL
    messages: list[ChatMessage]
    stream: bool = False
    temperature: float | None = 0.75
    max_tokens: int | None = 2048
    story_id: str | None = None
    chapter_hint: int | None = None


class LoreImportRequest(BaseModel):
    entries: list[dict[str, Any]] = Field(default_factory=list)
    lorebook_path: str | None = None


def _build_rag_system_injection(
    store: LoreStore | None,
    messages: list[ChatMessage],
    *,
    chapter_hint: int = 9999,
) -> str:
    if store is None or not messages:
        return ""
    recent_text = "\n".join(m.content for m in messages[-4:] if m.content)
    entities = extract_entities_from_text(recent_text, limit=12)
    lore_ctx, mem_ctx = store.format_context_bundle(
        recent_text,
        current_chapter=chapter_hint,
        entities=entities,
        max_words=850,
    )
    parts: list[str] = []
    if mem_ctx:
        parts.append(
            "CONTINUITY MEMORY (prior chapter events — maintain consistency seamlessly without recapping):\n"
            + mem_ctx
        )
    if lore_ctx:
        parts.append(
            "WORLD & LOREBOOK FACTS (weave naturally into narration, never sound like a wiki):\n"
            + lore_ctx
        )
    return "\n\n".join(parts)


def _inject_into_messages(messages: list[ChatMessage], rag_text: str) -> list[dict[str, str]]:
    out = [{"role": m.role, "content": m.content} for m in messages]
    if not rag_text:
        return out
    if out and out[0]["role"] == "system":
        out[0]["content"] = out[0]["content"].rstrip() + "\n\n" + rag_text
    else:
        out.insert(0, {"role": "system", "content": rag_text})
    return out


def create_app(
    store: LoreStore | None = None,
    *,
    ollama_url: str = llm.DEFAULT_URL,
    default_model: str = llm.DEFAULT_MODEL,
    chat_fn: Callable[[dict[str, Any]], str] | None = None,
) -> FastAPI:
    """Create the async FastAPI app exposing OpenAI-compatible endpoints for SillyTavern."""
    app = FastAPI(title="Agentic Lore-RAG API", version="0.4.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    base_url = ollama_url.rstrip("/")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "story_id": store.story_id if store else None,
            "embedder": store.embed_backend if store else None,
            "ollama_url": base_url,
            "default_model": default_model,
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        now = int(time.time())
        models = [default_model]
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                r = await client.get(f"{base_url}/api/tags")
                if r.status_code == 200:
                    names = [m["name"] for m in r.json().get("models", []) if m.get("name")]
                    if names:
                        models = names
        except Exception:
            pass
        return {
            "object": "list",
            "data": [{"id": m, "object": "model", "created": now, "owned_by": "local-ollama"} for m in models],
        }

    @app.post("/v1/lore/import")
    async def import_lore(req: LoreImportRequest) -> dict[str, Any]:
        if store is None:
            raise HTTPException(status_code=400, detail="Qdrant LoreStore is not initialized.")
        count = 0
        if req.lorebook_path:
            p = Path(req.lorebook_path).expanduser().resolve()
            if not p.is_file():
                raise HTTPException(status_code=404, detail=f"Lorebook not found: {p}")
            count += store.import_lorebook_json(p)
        if req.entries:
            parsed = [
                LoreEntry(
                    name=str(e.get("name") or "Lore Entry"),
                    category=str(e.get("category") or "world"),
                    content=str(e.get("content") or ""),
                    keys=list(e.get("keys") or [e.get("name") or ""]),
                    source="api",
                )
                for e in req.entries
                if e.get("content")
            ]
            count += store.upsert_lore(parsed)
        return {"imported": count, "story_id": store.story_id}

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest):
        rag_text = _build_rag_system_injection(
            store,
            req.messages,
            chapter_hint=req.chapter_hint or 9999,
        )
        enriched = _inject_into_messages(req.messages, rag_text)
        model_name = req.model or default_model
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        ollama_payload: dict[str, Any] = {
            "model": model_name,
            "messages": enriched,
            "stream": req.stream,
            "options": {
                "num_ctx": 8192,
                "num_predict": req.max_tokens or 2048,
                "temperature": req.temperature if req.temperature is not None else 0.75,
            },
        }

        # Testable hook for unit tests without live Ollama
        if chat_fn is not None:
            content = chat_fn(ollama_payload)
            if req.stream:
                async def _mock_stream() -> AsyncIterator[str]:
                    chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
                    done_chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    yield f"data: {json.dumps(done_chunk)}\n\n"
                    yield "data: [DONE]\n\n"

                return StreamingResponse(_mock_stream(), media_type="text/event-stream")

            return {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }

        if req.stream:
            async def _stream_ollama() -> AsyncIterator[str]:
                try:
                    async with httpx.AsyncClient(timeout=600.0) as client:
                        async with client.stream("POST", f"{base_url}/api/chat", json=ollama_payload) as resp:
                            if resp.status_code != 200:
                                body = await resp.aread()
                                err = {"error": {"message": body.decode("utf-8", errors="ignore")}}
                                yield f"data: {json.dumps(err)}\n\n"
                                yield "data: [DONE]\n\n"
                                return
                            first = True
                            async for line in resp.aiter_lines():
                                if not line.strip():
                                    continue
                                obj = json.loads(line)
                                token = (obj.get("message") or {}).get("content", "")
                                if token:
                                    delta: dict[str, str] = {"content": token}
                                    if first:
                                        delta["role"] = "assistant"
                                        first = False
                                    chunk = {
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_name,
                                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                    }
                                    yield f"data: {json.dumps(chunk)}\n\n"
                                if obj.get("done"):
                                    done_chunk = {
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_name,
                                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                                    }
                                    yield f"data: {json.dumps(done_chunk)}\n\n"
                                    yield "data: [DONE]\n\n"
                                    break
                except httpx.HTTPError as exc:
                    err = {"error": {"message": f"Ollama connection failed: {exc}"}}
                    yield f"data: {json.dumps(err)}\n\n"
                    yield "data: [DONE]\n\n"

            return StreamingResponse(_stream_ollama(), media_type="text/event-stream")

        try:
            async with httpx.AsyncClient(timeout=600.0) as client:
                resp = await client.post(f"{base_url}/api/chat", json=ollama_payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Ollama request failed: {exc}") from exc

        content = (data.get("message") or {}).get("content", "")
        return {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": data.get("prompt_eval_count", 0),
                "completion_tokens": data.get("eval_count", 0),
                "total_tokens": data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
            },
        }

    return app
