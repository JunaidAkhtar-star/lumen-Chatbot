"""Gemini API client wrapper with streaming, thinking, search grounding, and multimodal support."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

from dotenv import load_dotenv, set_key

from .attachments import AttachmentItem
from .config import ENV_FILE, THINKING_LEVELS, ChatConfig
from .session import ChatMessage, SourceCitation, TokenUsage
from .time_utils import (
    current_datetime_answer,
    current_datetime_instruction,
    is_current_time_query,
)


@dataclass
class StreamEvent:
    """Incremental event emitted during streaming."""

    kind: str  # "thought", "text", "done"
    delta: str = ""
    result: StreamResult | None = None


@dataclass
class StreamResult:
    """Final aggregated result of a Gemini response turn."""

    text: str = ""
    thoughts: str = ""
    sources: list[SourceCitation] = field(default_factory=list)
    search_queries: list[str] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    interrupted: bool = False


class ChatProviderError(Exception):
    """Human-friendly wrapper around model provider and network errors."""


class GeminiAPIError(ChatProviderError):
    """Human-friendly wrapper around Gemini SDK and network errors."""


def load_api_key(env_file: Path = ENV_FILE) -> str | None:
    """Load GEMINI_API_KEY or GOOGLE_API_KEY from .env or environment."""
    if env_file.exists():
        load_dotenv(dotenv_path=env_file, override=False)
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if key and key.strip() and key.strip() != "your_gemini_api_key_here":
        return key.strip()
    return None


def save_api_key(api_key: str, env_file: Path = ENV_FILE) -> Path:
    """Persist GEMINI_API_KEY into .env and update os.environ."""
    cleaned = api_key.strip()
    env_file.parent.mkdir(parents=True, exist_ok=True)
    if not env_file.exists():
        env_file.write_text("", encoding="utf-8")
    set_key(str(env_file), "GEMINI_API_KEY", cleaned)
    os.environ["GEMINI_API_KEY"] = cleaned
    return env_file


def format_api_error(exc: Exception) -> str:
    """Convert raw SDK/HTTP exceptions into actionable terminal messages."""
    msg = str(exc)
    lower = msg.lower()
    if "api_key_invalid" in lower or "api key not valid" in lower or "401" in lower or "403" in lower:
        return (
            "Invalid or unauthorized Gemini API key. "
            "Run /key to update your key or check https://aistudio.google.com/apikey."
        )
    if "429" in lower or "resource_exhausted" in lower or "quota" in lower:
        return (
            "Rate limit or quota exceeded (if Web Search is ON on a free-tier key, try '/web off'). "
            "Otherwise wait a moment or switch to '/model flash-lite'."
        )
    if "503" in lower or "unavailable" in lower:
        return (
            "Model is temporarily experiencing high demand (503). "
            "Try again in a moment or switch with '/model flash-lite' or '/model 3.5-flash'."
        )
    if "404" in lower or "not found" in lower and "model" in lower:
        return (
            f"Model not found or unavailable ({msg}). "
            "Run /models to see available Gemini models for your key."
        )
    if "getaddrinfo" in lower or "connect" in lower or "timeout" in lower or "network" in lower:
        return f"Network error while contacting Gemini API: {msg}"
    return f"Gemini API error: {msg}"


def _extract_chunk_parts(chunk: Any) -> tuple[str, str]:
    """Return (thought_delta, text_delta) from a streaming response chunk."""
    thought_parts: list[str] = []
    text_parts: list[str] = []

    candidates = getattr(chunk, "candidates", None) or []
    if candidates:
        content = getattr(candidates[0], "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            part_text = getattr(part, "text", None)
            if not part_text:
                continue
            if getattr(part, "thought", False):
                thought_parts.append(part_text)
            else:
                text_parts.append(part_text)

    if not thought_parts and not text_parts:
        fallback_text = getattr(chunk, "text", None)
        if fallback_text:
            text_parts.append(fallback_text)

    return "".join(thought_parts), "".join(text_parts)


def _extract_grounding(chunk: Any) -> tuple[list[SourceCitation], list[str]]:
    """Extract deduplicated citations and search queries from chunk grounding metadata."""
    sources: list[SourceCitation] = []
    queries: list[str] = []
    candidates = getattr(chunk, "candidates", None) or []
    for candidate in candidates:
        metadata = getattr(candidate, "grounding_metadata", None)
        if not metadata:
            continue
        for q in getattr(metadata, "web_search_queries", None) or []:
            if q and q not in queries:
                queries.append(q)
        for g_chunk in getattr(metadata, "grounding_chunks", None) or []:
            web = getattr(g_chunk, "web", None)
            if web:
                url = getattr(web, "uri", None) or ""
                title = getattr(web, "title", None) or url or "Source"
                if url:
                    sources.append(SourceCitation(title=title, url=url))
    return sources, queries


def _extract_usage(chunk: Any) -> TokenUsage | None:
    """Extract token usage from a chunk if present."""
    um = getattr(chunk, "usage_metadata", None)
    if not um:
        return None
    input_t = int(getattr(um, "prompt_token_count", 0) or 0)
    output_t = int(getattr(um, "candidates_token_count", 0) or 0)
    thoughts_t = int(getattr(um, "thoughts_token_count", 0) or 0)
    total_t = int(getattr(um, "total_token_count", 0) or (input_t + output_t + thoughts_t))
    return TokenUsage(
        input_tokens=input_t,
        output_tokens=output_t,
        thoughts_tokens=thoughts_t,
        total_tokens=total_t,
    )


class GeminiChatClient:
    """High-level wrapper over google.genai.Client for interactive terminal chat."""

    def __init__(
        self,
        api_key: str | None = None,
        client_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.api_key = api_key or load_api_key()
        if not self.api_key:
            raise GeminiAPIError("No GEMINI_API_KEY configured.")
        if client_factory is not None:
            self.client = client_factory(self.api_key)
        else:
            from google import genai

            self.client = genai.Client(api_key=self.api_key)

    def _types(self) -> Any:
        from google.genai import types

        return types

    def list_models(self) -> list[dict[str, str]]:
        """Return available generateContent Gemini models."""
        try:
            models: list[dict[str, str]] = []
            for m in self.client.models.list():
                name = getattr(m, "name", "") or ""
                short_name = name.removeprefix("models/")
                if "gemini" not in short_name.lower():
                    continue
                actions = getattr(m, "supported_actions", None) or []
                if actions and "generateContent" not in actions:
                    continue
                models.append(
                    {
                        "name": short_name,
                        "display_name": getattr(m, "display_name", short_name) or short_name,
                        "description": getattr(m, "description", "") or "",
                    }
                )
            models.sort(key=lambda item: item["name"])
            return models
        except Exception as exc:
            raise GeminiAPIError(format_api_error(exc)) from exc

    def validate_key(self) -> bool:
        """Verify that the API key can talk to the Gemini API."""
        try:
            pager = self.client.models.list(config={"page_size": 1})
            next(iter(pager), None)
            return True
        except Exception as exc:
            raise GeminiAPIError(format_api_error(exc)) from exc

    def build_config(self, config: ChatConfig, *, include_thinking: bool = True) -> Any:
        """Construct a google.genai.types.GenerateContentConfig from ChatConfig."""
        types = self._types()
        kwargs: dict[str, Any] = {
            "system_instruction": config.system_instruction + current_datetime_instruction(),
            "temperature": config.temperature,
        }

        if config.web_search:
            kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]

        if include_thinking and config.thinking in THINKING_LEVELS:
            budget = THINKING_LEVELS[config.thinking]
            if budget is not None:
                thinking_kwargs: dict[str, Any] = {"thinking_budget": budget}
                if budget != 0 and config.show_thoughts:
                    thinking_kwargs["include_thoughts"] = True
                kwargs["thinking_config"] = types.ThinkingConfig(**thinking_kwargs)

        return types.GenerateContentConfig(**kwargs)

    def build_history(self, messages: list[ChatMessage]) -> list[Any]:
        """Convert ChatSession messages into SDK Content history."""
        types = self._types()
        history: list[Any] = []
        for msg in messages:
            if not msg.text and not msg.attachments:
                continue
            text = msg.text
            if msg.role == "user" and msg.attachments:
                att_note = f"[Attached files: {', '.join(msg.attachments)}]\n\n"
                text = att_note + text
            history.append(
                types.Content(
                    role=msg.role,
                    parts=[types.Part.from_text(text=text)],
                )
            )
        return history

    def build_user_parts(
        self, prompt: str, attachments: list[AttachmentItem] | None = None
    ) -> list[Any]:
        """Build message parts combining prompt text and any attached files."""
        types = self._types()
        parts: list[Any] = []
        text_blocks: list[str] = []

        for item in attachments or []:
            if item.is_binary and item.raw_bytes is not None:
                parts.append(
                    types.Part.from_bytes(
                        data=item.raw_bytes,
                        mime_type=item.mime_type,
                    )
                )
            elif item.text_content is not None:
                text_blocks.append(
                    f"--- File: {item.display_name} ({item.mime_type}) ---\n"
                    f"{item.text_content}\n"
                    f"--- End of {item.display_name} ---"
                )

        combined_prompt = prompt
        if text_blocks:
            combined_prompt = "\n\n".join(text_blocks) + "\n\n" + prompt

        parts.append(types.Part.from_text(text=combined_prompt))
        return parts

    def stream_turn(
        self,
        *,
        prompt: str,
        history_messages: list[ChatMessage],
        config: ChatConfig,
        attachments: list[AttachmentItem] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> Iterator[StreamEvent]:
        """Stream a chat turn, yielding incremental events and a final StreamResult."""
        if not attachments and is_current_time_query(prompt):
            answer = current_datetime_answer()
            yield StreamEvent(kind="text", delta=answer)
            yield StreamEvent(kind="done", result=StreamResult(text=answer))
            return

        history = self.build_history(history_messages)
        user_parts = self.build_user_parts(prompt, attachments)

        def _open_stream(include_thinking: bool) -> Any:
            gen_config = self.build_config(config, include_thinking=include_thinking)
            chat = self.client.chats.create(
                model=config.model,
                config=gen_config,
                history=history,
            )
            if config.stream:
                return chat.send_message_stream(user_parts)
            return [chat.send_message(user_parts)]

        try:
            stream = _open_stream(include_thinking=True)
        except Exception as exc:
            msg = str(exc).lower()
            if "thinking" in msg or "budget" in msg:
                try:
                    stream = _open_stream(include_thinking=False)
                except Exception as inner_exc:
                    raise GeminiAPIError(format_api_error(inner_exc)) from inner_exc
            else:
                raise GeminiAPIError(format_api_error(exc)) from exc

        full_text: list[str] = []
        full_thoughts: list[str] = []
        seen_urls: set[str] = set()
        sources: list[SourceCitation] = []
        search_queries: list[str] = []
        latest_usage = TokenUsage()
        interrupted = False
        fallback_retried = False

        while True:
            try:
                for chunk in stream:
                    if should_cancel and should_cancel():
                        interrupted = True
                        break

                    thought_delta, text_delta = _extract_chunk_parts(chunk)
                    if thought_delta:
                        full_thoughts.append(thought_delta)
                        yield StreamEvent(kind="thought", delta=thought_delta)
                    if text_delta:
                        full_text.append(text_delta)
                        yield StreamEvent(kind="text", delta=text_delta)

                    chunk_sources, chunk_queries = _extract_grounding(chunk)
                    for src in chunk_sources:
                        if src.url not in seen_urls:
                            seen_urls.add(src.url)
                            sources.append(src)
                    for q in chunk_queries:
                        if q not in search_queries:
                            search_queries.append(q)

                    chunk_usage = _extract_usage(chunk)
                    if chunk_usage is not None:
                        latest_usage = chunk_usage
                break
            except KeyboardInterrupt:
                interrupted = True
                break
            except Exception as exc:
                msg = str(exc).lower()
                if (not fallback_retried) and not full_text and ("thinking" in msg or "budget" in msg):
                    fallback_retried = True
                    try:
                        stream = _open_stream(include_thinking=False)
                        continue
                    except Exception as inner_exc:
                        raise GeminiAPIError(format_api_error(inner_exc)) from inner_exc
                raise GeminiAPIError(format_api_error(exc)) from exc

        result = StreamResult(
            text="".join(full_text).strip(),
            thoughts="".join(full_thoughts).strip(),
            sources=sources,
            search_queries=search_queries,
            usage=latest_usage,
            interrupted=interrupted,
        )
        yield StreamEvent(kind="done", result=result)
