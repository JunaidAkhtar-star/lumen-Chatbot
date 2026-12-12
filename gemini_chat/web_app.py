"""Local web interface and HTTP API for Lumen."""

from __future__ import annotations

import base64
import binascii
import json
import mimetypes
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .attachments import (
    MAX_BINARY_FILE_BYTES,
    MAX_TEXT_FILE_BYTES,
    AttachmentItem,
    is_supported_binary_mime,
)
from .client import (
    ChatProviderError,
    GeminiAPIError,
    GeminiChatClient,
    load_api_key,
)
from .config import DEFAULT_MODEL, DEFAULT_OLLAMA_MODEL, MODES, SESSIONS_DIR, ChatConfig
from .ollama_client import OllamaChatClient
from .session import ChatSession, sanitize_session_name

STATIC_DIR = Path(__file__).with_name("web_static")
MAX_UPLOAD_BYTES = MAX_BINARY_FILE_BYTES

app = FastAPI(title="Lumen", docs_url=None, redoc_url=None)
app.mount("/assets", StaticFiles(directory=STATIC_DIR), name="assets")


class UploadedFile(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    mime_type: str = Field(default="application/octet-stream", max_length=150)
    data_base64: str = Field(max_length=28_000_000)


class ChatRequest(BaseModel):
    session: str = Field(min_length=1, max_length=100)
    prompt: str = Field(min_length=1, max_length=100_000)
    provider: Literal["gemini", "ollama"] = "gemini"
    model: str = Field(default="", max_length=200)
    mode: str = Field(default="general", max_length=50)
    web_search: bool | None = None
    attachments: list[UploadedFile] = Field(default_factory=list, max_length=10)


def _client(provider: str, model: str) -> GeminiChatClient | OllamaChatClient:
    if provider == "ollama":
        try:
            return OllamaChatClient(model=model)
        except ChatProviderError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    api_key = load_api_key()
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail=(
                "Gemini needs an API key. Add GEMINI_API_KEY to the local .env file, "
                "or choose Ollama for local inference."
            ),
        )
    try:
        return GeminiChatClient(api_key=api_key)
    except GeminiAPIError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _decode_attachments(
    uploads: list[UploadedFile], *, provider: str
) -> list[AttachmentItem]:
    attachments: list[AttachmentItem] = []
    total_bytes = 0
    for upload in uploads:
        safe_name = Path(upload.name.replace("\\", "/")).name
        if not safe_name or safe_name in {".", ".."}:
            raise HTTPException(status_code=400, detail="Invalid attachment filename.")
        try:
            raw = base64.b64decode(upload.data_base64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid file data for {safe_name}.") from exc
        total_bytes += len(raw)
        if total_bytes > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Attachments exceed the 20 MB total upload limit.",
            )

        mime_type = upload.mime_type
        if not mime_type or mime_type == "application/octet-stream":
            mime_type = mimetypes.guess_type(safe_name)[0] or "application/octet-stream"
        if is_supported_binary_mime(mime_type):
            if len(raw) > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=f"{safe_name} exceeds the 20 MB attachment limit.",
                )
            if provider == "ollama" and not mime_type.startswith("image/"):
                raise HTTPException(
                    status_code=415,
                    detail="Ollama accepts image and text attachments; use Gemini for PDF/audio/video.",
                )
            attachments.append(
                AttachmentItem(
                    path=Path(safe_name),
                    display_name=safe_name,
                    mime_type=mime_type,
                    is_binary=True,
                    raw_bytes=raw,
                    size_bytes=len(raw),
                )
            )
            continue

        if len(raw) > MAX_TEXT_FILE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"{safe_name} exceeds the 512 KB text attachment limit.",
            )
        if b"\x00" in raw:
            raise HTTPException(
                status_code=415,
                detail=f"{safe_name} is not a supported text or binary attachment.",
            )
        attachments.append(
            AttachmentItem(
                path=Path(safe_name),
                display_name=safe_name,
                mime_type=mime_type if mime_type.startswith("text/") else "text/plain",
                is_binary=False,
                text_content=raw.decode("utf-8", errors="replace"),
                size_bytes=len(raw),
            )
        )
    return attachments


def _event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/")
def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def status() -> dict[str, Any]:
    has_gemini_key = bool(load_api_key())
    provider = "ollama" if load_default_provider() == "ollama" else "gemini"
    return {
        "default_provider": provider,
        "default_model": DEFAULT_OLLAMA_MODEL if provider == "ollama" else DEFAULT_MODEL,
        "has_gemini_key": has_gemini_key,
        "ollama_host": "localhost:11434",
        "modes": [{"id": key, "label": info["label"]} for key, info in MODES.items()],
    }


def load_default_provider() -> str:
    import os

    return os.getenv("CHAT_PROVIDER", "gemini").lower()


@app.get("/api/models")
def models(provider: Literal["gemini", "ollama"] = Query(default="gemini")) -> dict[str, Any]:
    if provider == "gemini" and not load_api_key():
        return {"models": [], "error": "Set GEMINI_API_KEY in .env to load Gemini models."}
    client = _client(provider, DEFAULT_OLLAMA_MODEL if provider == "ollama" else DEFAULT_MODEL)
    try:
        return {"models": client.list_models()}
    except ChatProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/api/sessions")
def sessions() -> list[dict[str, Any]]:
    entries = ChatSession.list_sessions(SESSIONS_DIR)
    return [
        {
            "name": item["name"],
            "messages": item["messages"],
            "updated_at": item["updated_at"],
            "preview": item["preview"],
        }
        for item in entries
    ]


@app.post("/api/sessions", status_code=201)
def create_session() -> dict[str, str]:
    name = f"web-{uuid.uuid4().hex[:10]}"
    session = ChatSession(name=name, sessions_dir=SESSIONS_DIR)
    session.save(metadata={"provider": load_default_provider()})
    return {"name": name}


@app.get("/api/sessions/{name}")
def get_session(name: str) -> dict[str, Any]:
    safe_name = sanitize_session_name(name)
    try:
        session = ChatSession.load(safe_name, sessions_dir=SESSIONS_DIR)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Chat session not found.") from exc
    return {
        "name": session.name,
        "metadata": session.metadata,
        "total_usage": session.total_usage.__dict__,
        "messages": [message.to_dict() for message in session.messages],
    }


@app.delete("/api/sessions/{name}", status_code=204, response_class=Response)
def delete_session(name: str) -> Response:
    if not ChatSession.delete_session(name, sessions_dir=SESSIONS_DIR):
        raise HTTPException(status_code=404, detail="Chat session not found.")
    return Response(status_code=204)


@app.post("/api/chat")
def chat(body: ChatRequest) -> StreamingResponse:
    if not body.prompt.strip():
        raise HTTPException(status_code=422, detail="Enter a message before sending.")
    if body.mode not in MODES:
        raise HTTPException(status_code=422, detail="Choose a valid assistant persona.")

    safe_name = sanitize_session_name(body.session)
    try:
        session = ChatSession.load(safe_name, sessions_dir=SESSIONS_DIR)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Create or select a chat session first.") from exc

    model = body.model.strip() or (
        DEFAULT_OLLAMA_MODEL if body.provider == "ollama" else DEFAULT_MODEL
    )
    client = _client(body.provider, model)
    attachments = _decode_attachments(body.attachments, provider=body.provider)
    config = ChatConfig(
        provider=body.provider,
        model=model,
        mode=body.mode,
        web_search=(
            body.web_search if body.web_search is not None else body.provider == "ollama"
        ),
        auto_save=True,
    )
    history = list(session.messages)
    attachment_names = [item.display_name for item in attachments]

    def stream():
        yield _event("start", {"session": safe_name})
        try:
            result = None
            for item in client.stream_turn(
                prompt=body.prompt.strip(),
                history_messages=history,
                config=config,
                attachments=attachments,
            ):
                if item.kind == "text":
                    yield _event("delta", {"text": item.delta})
                elif item.kind == "status":
                    yield _event("status", {"message": item.delta})
                elif item.kind == "thought" and config.show_thoughts:
                    yield _event("thought", {"text": item.delta})
                elif item.kind == "done":
                    result = item.result

            if result is None:
                raise ChatProviderError("The provider ended without a final response.")

            session.add_user_message(body.prompt.strip(), attachments=attachment_names)
            session.add_model_message(
                result.text or "[Interrupted before output]",
                thoughts=result.thoughts,
                model=model,
                sources=result.sources,
                search_queries=result.search_queries,
                usage=result.usage,
            )
            session.save(
                metadata={
                    "provider": body.provider,
                    "model": model,
                    "mode": body.mode,
                }
            )
            yield _event(
                "done",
                {
                    "session": safe_name,
                    "sources": [source.__dict__ for source in result.sources],
                    "search_queries": result.search_queries,
                    "usage": result.usage.__dict__,
                    "interrupted": result.interrupted,
                },
            )
        except ChatProviderError as exc:
            yield _event("error", {"message": str(exc)})
        except Exception as exc:
            yield _event("error", {"message": f"Could not complete the response: {exc}"})

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )
