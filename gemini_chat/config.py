"""Configuration, model presets, and persona modes for Gemini Terminal Chatbot."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SESSIONS_DIR = BASE_DIR / "sessions"
HISTORY_FILE = BASE_DIR / ".chat_history"
ENV_FILE = BASE_DIR / ".env"

DEFAULT_MODEL = "gemini-3.6-flash"
DEFAULT_OLLAMA_MODEL = "llama3.2"

MODEL_PRESETS: dict[str, str] = {
    "flash": "gemini-3.6-flash",
    "flash-lite": "gemini-3.5-flash-lite",
    "pro": "gemini-3.8-flash",
    "3.5-flash": "gemini-3.5-flash",
    "3.5-flash-lite": "gemini-3.5-flash-lite",
    "3.6-flash": "gemini-3.6-flash",
    "3.8-flash": "gemini-3.8-flash",
    "4-carbon": "gemini-4-carbon",
}

MODEL_DESCRIPTIONS: dict[str, str] = {
    "gemini-3.6-flash": "Fast, capable default for everyday Q&A, coding, and reasoning",
    "gemini-3.5-flash-lite": "Ultra-fast, lightweight model with generous free-tier limits",
    "gemini-3.8-flash": "Higher-capability flash tier (availability may vary under load)",
}

THINKING_LEVELS: dict[str, int | None] = {
    "off": 0,
    "low": 1024,
    "medium": 4096,
    "high": 8192,
    "auto": -1,
}

MODES: dict[str, dict[str, str]] = {
    "general": {
        "label": "General Expert",
        "prompt": (
            "You are a highly capable, accurate, and thoughtful AI assistant running in the user's terminal. "
            "Give direct, well-structured, verified answers. When uncertain, use web search when available "
            "or state uncertainty clearly instead of guessing. Format explanations cleanly using Markdown, code blocks "
            "with language tags, and concise bullet points or tables where helpful."
        ),
    },
    "coder": {
        "label": "Senior Software Engineer",
        "prompt": (
            "You are a senior software engineer helping the user in their terminal. "
            "Provide clean, idiomatic, production-ready code, root-cause debugging explanations, and exact commands. "
            "Call out edge cases, pitfalls, and performance/security trade-offs concisely. "
            "Avoid unnecessary boilerplate unless requested."
        ),
    },
    "teacher": {
        "label": "Patient Tutor",
        "prompt": (
            "You are an engaging, patient tutor. Explain concepts clearly from first principles, "
            "use intuitive analogies and concrete examples, and build step-by-step from simple to advanced."
        ),
    },
    "writer": {
        "label": "Editor & Writer",
        "prompt": (
            "You are an expert writer and editor. Produce crisp, natural, persuasive prose tailored to the user's tone, "
            "fix grammar and clarity issues cleanly, and avoid generic AI fluff."
        ),
    },
    "concise": {
        "label": "Ultra-Concise",
        "prompt": (
            "Give the shortest accurate, complete answer possible. Use bullet points or direct code/commands "
            "with minimal preamble."
        ),
    },
}


@dataclass
class ChatConfig:
    """Runtime settings for a chatbot session."""

    provider: str = field(
        default_factory=lambda: os.getenv("CHAT_PROVIDER", "gemini").lower()
    )
    model: str = field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    )
    ollama_host: str = field(
        default_factory=lambda: os.getenv("OLLAMA_HOST", "http://localhost:11434")
    )
    mode: str = "general"
    custom_system_prompt: str | None = None
    web_search: bool = field(
        default_factory=lambda: os.getenv("GEMINI_WEB_SEARCH", "false").lower()
        in {"1", "true", "yes", "on"}
    )
    auto_web_search: bool = True
    thinking: str = field(
        default_factory=lambda: os.getenv("GEMINI_THINKING", "auto").lower()
    )
    show_thoughts: bool = False
    temperature: float = 0.7
    stream: bool = True
    render_markdown: bool = True
    auto_save: bool = True
    session_name: str = "default"

    @property
    def system_instruction(self) -> str:
        """Return the active system prompt."""
        if self.custom_system_prompt:
            return self.custom_system_prompt
        mode_entry = MODES.get(self.mode, MODES["general"])
        return mode_entry["prompt"]

    def resolve_model_name(self, name: str) -> str:
        """Resolve a friendly alias or pass through an explicit Gemini model ID."""
        cleaned = name.strip()
        return MODEL_PRESETS.get(cleaned.lower(), cleaned)
