"""Conversation history, persistence, and Markdown export for Gemini Terminal Chatbot."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import SESSIONS_DIR


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sanitize_session_name(name: str) -> str:
    """Sanitize a session name into a safe filename stem."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip()).strip("-")
    return cleaned or "default"


@dataclass
class SourceCitation:
    """A grounding web source returned by Google Search."""

    title: str
    url: str


@dataclass
class TokenUsage:
    """Token counts for a single response or cumulative session."""

    input_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0
    total_tokens: int = 0

    def add(self, other: TokenUsage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.thoughts_tokens += other.thoughts_tokens
        self.total_tokens += other.total_tokens


@dataclass
class ChatMessage:
    """Single user or assistant turn stored in session history."""

    role: str  # "user" or "model"
    text: str
    timestamp: str = field(default_factory=_now_iso)
    thoughts: str = ""
    model: str = ""
    sources: list[SourceCitation] = field(default_factory=list)
    search_queries: list[str] = field(default_factory=list)
    attachments: list[str] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChatMessage:
        sources = [SourceCitation(**s) for s in data.get("sources", [])]
        usage_data = data.get("usage") or {}
        usage = TokenUsage(
            input_tokens=int(usage_data.get("input_tokens", 0)),
            output_tokens=int(usage_data.get("output_tokens", 0)),
            thoughts_tokens=int(usage_data.get("thoughts_tokens", 0)),
            total_tokens=int(usage_data.get("total_tokens", 0)),
        )
        return cls(
            role=data["role"],
            text=data.get("text", ""),
            timestamp=data.get("timestamp", _now_iso()),
            thoughts=data.get("thoughts", ""),
            model=data.get("model", ""),
            sources=sources,
            search_queries=list(data.get("search_queries", [])),
            attachments=list(data.get("attachments", [])),
            usage=usage,
        )


class ChatSession:
    """Manages conversation turns, token totals, persistence, and export."""

    def __init__(self, name: str = "default", sessions_dir: Path = SESSIONS_DIR) -> None:
        self.name = sanitize_session_name(name)
        self.sessions_dir = sessions_dir
        self.messages: list[ChatMessage] = []
        self.total_usage = TokenUsage()
        self.created_at = _now_iso()
        self.updated_at = self.created_at
        self.metadata: dict[str, Any] = {}

    def add_user_message(
        self, text: str, attachments: list[str] | None = None
    ) -> ChatMessage:
        msg = ChatMessage(
            role="user",
            text=text,
            attachments=list(attachments or []),
        )
        self.messages.append(msg)
        self.updated_at = _now_iso()
        return msg

    def add_model_message(
        self,
        text: str,
        *,
        thoughts: str = "",
        model: str = "",
        sources: list[SourceCitation] | None = None,
        search_queries: list[str] | None = None,
        usage: TokenUsage | None = None,
    ) -> ChatMessage:
        msg_usage = usage or TokenUsage()
        msg = ChatMessage(
            role="model",
            text=text,
            thoughts=thoughts,
            model=model,
            sources=list(sources or []),
            search_queries=list(search_queries or []),
            usage=msg_usage,
        )
        self.messages.append(msg)
        self.total_usage.add(msg_usage)
        self.updated_at = _now_iso()
        return msg

    def pop_last_turn(self) -> tuple[ChatMessage | None, ChatMessage | None]:
        """Remove and return the last (user, model) turn pair, or single trailing message."""
        if not self.messages:
            return None, None
        last_model: ChatMessage | None = None
        last_user: ChatMessage | None = None
        if self.messages[-1].role == "model":
            last_model = self.messages.pop()
            self._recalculate_usage()
        if self.messages and self.messages[-1].role == "user":
            last_user = self.messages.pop()
        self.updated_at = _now_iso()
        return last_user, last_model

    def clear(self) -> None:
        self.messages.clear()
        self.total_usage = TokenUsage()
        self.updated_at = _now_iso()

    def last_model_text(self) -> str | None:
        for msg in reversed(self.messages):
            if msg.role == "model" and msg.text:
                return msg.text
        return None

    def last_code_block(self) -> str | None:
        text = self.last_model_text()
        if not text:
            return None
        blocks = re.findall(r"```[a-zA-Z0-9_+-]*\n(.*?)```", text, flags=re.DOTALL)
        if not blocks:
            return None
        return blocks[-1].rstrip()

    def _recalculate_usage(self) -> None:
        total = TokenUsage()
        for msg in self.messages:
            if msg.role == "model":
                total.add(msg.usage)
        self.total_usage = total

    def session_path(self, name: str | None = None) -> Path:
        target = sanitize_session_name(name or self.name)
        return self.sessions_dir / f"{target}.json"

    def save(self, name: str | None = None, metadata: dict[str, Any] | None = None) -> Path:
        if name:
            self.name = sanitize_session_name(name)
        if metadata is not None:
            self.metadata = dict(metadata)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        path = self.session_path()
        payload = {
            "name": self.name,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": self.metadata,
            "total_usage": asdict(self.total_usage),
            "messages": [m.to_dict() for m in self.messages],
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, name: str, sessions_dir: Path = SESSIONS_DIR) -> ChatSession:
        safe_name = sanitize_session_name(name)
        path = sessions_dir / f"{safe_name}.json"
        if not path.exists():
            raise FileNotFoundError(f"Session '{safe_name}' not found at {path}")
        raw = json.loads(path.read_text(encoding="utf-8"))
        session = cls(name=raw.get("name", safe_name), sessions_dir=sessions_dir)
        session.created_at = raw.get("created_at", session.created_at)
        session.updated_at = raw.get("updated_at", session.updated_at)
        session.metadata = raw.get("metadata", {})
        session.messages = [ChatMessage.from_dict(m) for m in raw.get("messages", [])]
        session._recalculate_usage()
        return session

    @classmethod
    def list_sessions(cls, sessions_dir: Path = SESSIONS_DIR) -> list[dict[str, Any]]:
        if not sessions_dir.exists():
            return []
        entries: list[dict[str, Any]] = []
        for path in sorted(sessions_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                messages = raw.get("messages", [])
                preview = ""
                for m in messages:
                    if m.get("role") == "user" and m.get("text"):
                        preview = m["text"].replace("\n", " ")[:60]
                        break
                entries.append(
                    {
                        "name": raw.get("name", path.stem),
                        "messages": len(messages),
                        "updated_at": raw.get("updated_at", ""),
                        "preview": preview,
                        "path": path,
                    }
                )
            except (json.JSONDecodeError, OSError):
                continue
        return entries

    @classmethod
    def delete_session(cls, name: str, sessions_dir: Path = SESSIONS_DIR) -> bool:
        path = sessions_dir / f"{sanitize_session_name(name)}.json"
        if path.exists():
            path.unlink()
            return True
        return False

    def export_markdown(self, output_path: Path) -> Path:
        provider = str(self.metadata.get("provider", "gemini")).capitalize()
        lines: list[str] = [
            f"# Gemini Chat Session: {self.name}",
            "",
            f"- Created: {self.created_at}",
            f"- Updated: {self.updated_at}",
            f"- Total tokens: {self.total_usage.total_tokens:,}",
            "",
            "---",
            "",
        ]
        for msg in self.messages:
            heading = (
                "## You"
                if msg.role == "user"
                else f"## {provider} ({msg.model or 'model'})"
            )
            lines.append(heading)
            if msg.attachments:
                lines.append(f"*Attachments: {', '.join(msg.attachments)}*")
                lines.append("")
            lines.append(msg.text)
            if msg.sources:
                lines.append("")
                lines.append("**Sources:**")
                for idx, src in enumerate(msg.sources, start=1):
                    lines.append(f"{idx}. [{src.title}]({src.url})")
            lines.append("")
            lines.append("---")
            lines.append("")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("\n".join(lines), encoding="utf-8")
        return output_path
