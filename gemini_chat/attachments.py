"""File attachment loading and multimodal formatting for Gemini Terminal Chatbot."""

from __future__ import annotations

import mimetypes
from dataclasses import dataclass
from pathlib import Path

MAX_TEXT_FILE_BYTES = 512 * 1024  # 512 KB per text/code file
MAX_BINARY_FILE_BYTES = 20 * 1024 * 1024  # 20 MB inline limit

BINARY_MIME_PREFIXES = ("image/", "audio/", "video/")
BINARY_MIME_EXACT = {"application/pdf"}

TEXT_EXTENSIONS = {
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".c", ".cpp", ".h", ".hpp",
    ".cs", ".go", ".rs", ".rb", ".php", ".swift", ".kt", ".scala", ".sh",
    ".bash", ".zsh", ".ps1", ".bat", ".cmd", ".sql", ".html", ".htm", ".css",
    ".scss", ".xml", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf",
    ".env", ".md", ".markdown", ".rst", ".txt", ".log", ".csv", ".tsv",
    ".dockerfile", ".gitignore", ".r", ".m", ".lua", ".pl", ".dart", ".vue",
}


@dataclass
class AttachmentItem:
    """Represents a validated local file attachment ready to send to Gemini."""

    path: Path
    display_name: str
    mime_type: str
    is_binary: bool
    text_content: str | None = None
    raw_bytes: bytes | None = None
    size_bytes: int = 0


def guess_mime_type(path: Path) -> str:
    """Determine MIME type for a file path."""
    mime, _ = mimetypes.guess_type(str(path))
    if mime:
        return mime
    ext = path.suffix.lower()
    if ext == ".md":
        return "text/markdown"
    if ext in {".ts", ".tsx"}:
        return "text/typescript"
    if ext in {".yml", ".yaml"}:
        return "text/yaml"
    if ext in TEXT_EXTENSIONS:
        return "text/plain"
    return "application/octet-stream"


def is_supported_binary_mime(mime_type: str) -> bool:
    """Return True if Gemini accepts this binary MIME type inline."""
    return mime_type in BINARY_MIME_EXACT or mime_type.startswith(BINARY_MIME_PREFIXES)


def load_attachment(file_path: str | Path) -> AttachmentItem:
    """Load a local file for inclusion in a Gemini prompt."""
    path = Path(file_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    if not path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")

    size = path.stat().st_size
    mime_type = guess_mime_type(path)
    ext = path.suffix.lower()

    if is_supported_binary_mime(mime_type):
        if size > MAX_BINARY_FILE_BYTES:
            raise ValueError(
                f"Binary file '{path.name}' is {size / (1024 * 1024):.1f} MB "
                f"(max {MAX_BINARY_FILE_BYTES // (1024 * 1024)} MB)."
            )
        return AttachmentItem(
            path=path,
            display_name=path.name,
            mime_type=mime_type,
            is_binary=True,
            raw_bytes=path.read_bytes(),
            size_bytes=size,
        )

    if ext in TEXT_EXTENSIONS or mime_type.startswith("text/") or mime_type in {
        "application/json",
        "application/xml",
        "application/javascript",
    }:
        if size > MAX_TEXT_FILE_BYTES:
            raise ValueError(
                f"Text file '{path.name}' is {size / 1024:.1f} KB "
                f"(max {MAX_TEXT_FILE_BYTES // 1024} KB)."
            )
        content = path.read_text(encoding="utf-8", errors="replace")
        return AttachmentItem(
            path=path,
            display_name=path.name,
            mime_type=mime_type,
            is_binary=False,
            text_content=content,
            size_bytes=size,
        )

    # Fallback: try decoding as UTF-8 text if small enough
    if size <= MAX_TEXT_FILE_BYTES:
        raw = path.read_bytes()
        if b"\x00" not in raw:
            return AttachmentItem(
                path=path,
                display_name=path.name,
                mime_type="text/plain",
                is_binary=False,
                text_content=raw.decode("utf-8", errors="replace"),
                size_bytes=size,
            )

    raise ValueError(
        f"Unsupported file type '{mime_type}' for '{path.name}'. "
        "Supported: text/code files, images, PDFs, audio, and video."
    )
