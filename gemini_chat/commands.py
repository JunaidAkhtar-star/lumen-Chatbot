"""Slash command handlers, inline @file parsing, and clipboard helpers."""

from __future__ import annotations

import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .attachments import AttachmentItem, load_attachment
from .config import MODES, MODEL_PRESETS, THINKING_LEVELS, ChatConfig
from .session import ChatSession, sanitize_session_name

if TYPE_CHECKING:
    from .client import GeminiChatClient
    from .ollama_client import OllamaChatClient
    from .ui import TerminalUI


@dataclass
class CommandResult:
    """Outcome of executing a slash command."""

    action: str = "continue"  # "continue", "exit", "retry", "prompt"
    prompt_text: str = ""


def copy_to_clipboard(text: str) -> bool:
    """Copy text to the system clipboard using pyperclip or Windows clip."""
    try:
        import pyperclip

        pyperclip.copy(text)
        return True
    except Exception:
        pass

    try:
        subprocess.run(
            ["clip"],
            input=text.encode("utf-16le"),
            check=True,
        )
        return True
    except Exception:
        return False


def extract_inline_attachments(
    text: str, staged: list[AttachmentItem]
) -> tuple[str, list[AttachmentItem], list[str]]:
    """
    Detect @path/to/file tokens in user text, load existing files, and return:
    (cleaned_prompt, combined_attachments, warnings).
    """
    pattern = re.compile(r'(?<!\S)@(?:"([^"]+)"|([^\s]+))')
    combined = list(staged)
    seen_paths = {item.path for item in combined}
    warnings: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        raw_path = (match.group(1) or match.group(2) or "").rstrip(",;:!?")
        if not raw_path:
            return match.group(0)
        candidate = Path(raw_path).expanduser()
        if candidate.exists() and candidate.is_file():
            try:
                item = load_attachment(candidate)
                if item.path not in seen_paths:
                    combined.append(item)
                    seen_paths.add(item.path)
                return f"[attached file: {item.display_name}]"
            except Exception as exc:
                warnings.append(str(exc))
                return match.group(0)
        # If it clearly looks like a path with directory separator, warn the user
        if "/" in raw_path or "\\" in raw_path:
            warnings.append(f"Attachment not found: {raw_path}")
        return match.group(0)

    cleaned = pattern.sub(_replace, text).strip()
    return cleaned, combined, warnings


def _parse_bool_toggle(arg: str, current: bool) -> bool | None:
    val = arg.strip().lower()
    if not val:
        return not current
    if val in {"on", "true", "1", "yes", "enable"}:
        return True
    if val in {"off", "false", "0", "no", "disable"}:
        return False
    return None


def handle_command(
    raw_input: str,
    *,
    config: ChatConfig,
    session: ChatSession,
    client: GeminiChatClient | OllamaChatClient,
    ui: TerminalUI,
    attachments: list[AttachmentItem],
    on_save_key: callable | None = None,
) -> CommandResult:
    """Execute a /slash command and return the resulting CommandResult."""
    stripped = raw_input.strip()
    parts = stripped.split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in {"/exit", "/quit", "/q"}:
        if config.auto_save and session.messages:
            session.save(metadata={"provider": config.provider, "model": config.model, "mode": config.mode})
        return CommandResult(action="exit")

    if cmd in {"/help", "/?"}:
        ui.print_help(provider=config.provider)
        return CommandResult()

    if cmd == "/model":
        if not arg:
            ui.info(f"Current model: {config.model}")
            if config.provider == "gemini":
                ui.info(
                    f"Quick aliases: {', '.join(f'{k}={v}' for k, v in MODEL_PRESETS.items())}"
                )
            else:
                ui.info("Use /models to list installed Ollama models.")
            return CommandResult()
        resolved = arg if config.provider == "ollama" else config.resolve_model_name(arg)
        config.model = resolved
        ui.success(f"Switched model to '{config.model}'.")
        return CommandResult()

    if cmd == "/models":
        try:
            models = client.list_models()
            ui.print_models(models, config.model, provider=config.provider)
        except Exception as exc:
            ui.error(str(exc))
        return CommandResult()

    if cmd == "/web":
        new_val = _parse_bool_toggle(arg, config.web_search)
        if new_val is None:
            ui.error("Usage: /web [on|off]")
            return CommandResult()
        config.web_search = new_val
        config.auto_web_search = new_val
        state = "ON (web search enabled)" if new_val else "OFF"
        ui.success(f"Web search is now {state}.")
        return CommandResult()

    if cmd == "/think":
        if config.provider == "ollama":
            ui.error("Explicit thinking budgets are currently supported only by Gemini.")
            return CommandResult()
        if not arg:
            ui.info(f"Current thinking level: {config.thinking} (options: {', '.join(THINKING_LEVELS)})")
            return CommandResult()
        level = arg.lower()
        if level not in THINKING_LEVELS:
            ui.error(f"Invalid thinking level '{arg}'. Choose: {', '.join(THINKING_LEVELS)}")
            return CommandResult()
        config.thinking = level
        ui.success(f"Thinking level set to '{level}'.")
        return CommandResult()

    if cmd == "/thoughts":
        if config.provider == "ollama":
            ui.error("Reasoning-trace display is currently supported only by Gemini.")
            return CommandResult()
        new_val = _parse_bool_toggle(arg, config.show_thoughts)
        if new_val is None:
            ui.error("Usage: /thoughts [on|off]")
            return CommandResult()
        config.show_thoughts = new_val
        ui.success(f"Reasoning trace display is now {'ON' if new_val else 'OFF'}.")
        return CommandResult()

    if cmd == "/mode":
        if not arg:
            ui.info(f"Current mode: {config.mode}")
            for key, info in MODES.items():
                marker = " (active)" if key == config.mode else ""
                ui.console.print(f"  [bold magenta]{key}[/]{marker}: {info['label']}")
            return CommandResult()
        mode_key = arg.lower()
        if mode_key not in MODES:
            ui.error(f"Unknown mode '{arg}'. Available: {', '.join(MODES)}")
            return CommandResult()
        config.mode = mode_key
        config.custom_system_prompt = None
        ui.success(f"Switched mode to '{mode_key}' ({MODES[mode_key]['label']}).")
        return CommandResult()

    if cmd == "/system":
        if not arg:
            ui.info(f"Active system prompt:\n{config.system_instruction}")
            return CommandResult()
        if arg.lower() in {"reset", "clear", "default"}:
            config.custom_system_prompt = None
            ui.success(f"Reset system prompt to '{config.mode}' mode default.")
            return CommandResult()
        config.custom_system_prompt = arg
        ui.success("Custom system prompt updated.")
        return CommandResult()

    if cmd == "/temp":
        if not arg:
            ui.info(f"Current temperature: {config.temperature}")
            return CommandResult()
        try:
            val = float(arg)
            if not 0.0 <= val <= 2.0:
                raise ValueError
            config.temperature = val
            ui.success(f"Temperature set to {val}.")
        except ValueError:
            ui.error("Temperature must be a number between 0.0 and 2.0.")
        return CommandResult()

    if cmd == "/attach":
        if not arg:
            ui.error("Usage: /attach <file_path>")
            return CommandResult()
        try:
            tokens = shlex.split(arg)
        except ValueError:
            tokens = [arg]
        for tok in tokens:
            try:
                item = load_attachment(tok)
                if any(existing.path == item.path for existing in attachments):
                    ui.warning(f"Already attached: {item.display_name}")
                else:
                    attachments.append(item)
                    ui.success(
                        f"Attached '{item.display_name}' ({item.mime_type}, {item.size_bytes:,} bytes)."
                    )
            except Exception as exc:
                ui.error(str(exc))
        return CommandResult()

    if cmd == "/attachments":
        if arg.lower() == "clear":
            attachments.clear()
            ui.success("Cleared all staged attachments.")
            return CommandResult()
        if not attachments:
            ui.info("No attachments staged. Use /attach <path> or @path in your message.")
        else:
            for idx, item in enumerate(attachments, start=1):
                ui.console.print(f"  {idx}. [cyan]{item.display_name}[/] ({item.mime_type})")
            ui.info("Use '/attachments clear' to remove them.")
        return CommandResult()

    if cmd == "/copy":
        if arg.lower() == "code":
            code = session.last_code_block()
            if not code:
                ui.warning("No code block found in the last response.")
                return CommandResult()
            if copy_to_clipboard(code):
                ui.success("Copied last code block to clipboard.")
            else:
                ui.error("Could not access clipboard.")
            return CommandResult()
        last_text = session.last_model_text()
        if not last_text:
            ui.warning("No assistant response to copy yet.")
            return CommandResult()
        if copy_to_clipboard(last_text):
            ui.success("Copied last response to clipboard.")
        else:
            ui.error("Could not access clipboard.")
        return CommandResult()

    if cmd == "/undo":
        last_user, last_model = session.pop_last_turn()
        if not last_user and not last_model:
            ui.warning("Nothing to undo.")
            return CommandResult()
        if config.auto_save:
            session.save(metadata={"provider": config.provider, "model": config.model, "mode": config.mode})
        ui.success("Removed the last turn from conversation history.")
        return CommandResult()

    if cmd == "/retry":
        if not session.messages:
            ui.warning("No previous prompt to retry.")
            return CommandResult()
        last_user, _ = session.pop_last_turn()
        if not last_user:
            ui.warning("Could not find a user prompt to retry.")
            return CommandResult()
        ui.info("Regenerating response...")
        return CommandResult(action="retry", prompt_text=last_user.text)

    if cmd == "/clear":
        session.clear()
        attachments.clear()
        ui.success("Cleared current conversation history.")
        return CommandResult()

    if cmd == "/new":
        if config.auto_save and session.messages:
            session.save(metadata={"provider": config.provider, "model": config.model, "mode": config.mode})
        new_name = sanitize_session_name(arg) if arg else sanitize_session_name(
            f"chat-{len(ChatSession.list_sessions(session.sessions_dir)) + 1}"
        )
        session.name = new_name
        session.clear()
        attachments.clear()
        config.session_name = new_name
        ui.success(f"Started new session '{new_name}'.")
        return CommandResult()

    if cmd == "/save":
        target = sanitize_session_name(arg) if arg else session.name
        path = session.save(
            target,
            metadata={"provider": config.provider, "model": config.model, "mode": config.mode},
        )
        config.session_name = session.name
        ui.success(f"Saved session '{session.name}' -> {path}")
        return CommandResult()

    if cmd == "/load":
        if not arg:
            ui.error("Usage: /load <session_name>")
            return CommandResult()
        try:
            loaded = ChatSession.load(arg, sessions_dir=session.sessions_dir)
            session.name = loaded.name
            session.messages = loaded.messages
            session.total_usage = loaded.total_usage
            session.created_at = loaded.created_at
            session.updated_at = loaded.updated_at
            session.metadata = loaded.metadata
            config.session_name = loaded.name
            loaded_provider = loaded.metadata.get("provider", config.provider)
            if loaded_provider == config.provider and "model" in loaded.metadata:
                config.model = loaded.metadata["model"]
            elif loaded_provider != config.provider:
                ui.warning(
                    f"Session was created with {loaded_provider}; keeping current "
                    f"provider ({config.provider}) and model ({config.model})."
                )
            if "mode" in loaded.metadata and loaded.metadata["mode"] in MODES:
                config.mode = loaded.metadata["mode"]
            ui.success(f"Loaded session '{session.name}' ({len(session.messages)} messages).")
        except FileNotFoundError as exc:
            ui.error(str(exc))
        return CommandResult()

    if cmd == "/sessions":
        entries = ChatSession.list_sessions(session.sessions_dir)
        ui.print_sessions(entries, session.name)
        return CommandResult()

    if cmd == "/delete":
        if not arg:
            ui.error("Usage: /delete <session_name>")
            return CommandResult()
        if ChatSession.delete_session(arg, sessions_dir=session.sessions_dir):
            ui.success(f"Deleted session '{sanitize_session_name(arg)}'.")
        else:
            ui.warning(f"Session '{arg}' not found.")
        return CommandResult()

    if cmd == "/export":
        target_path = Path(arg) if arg else Path(f"{session.name}.md")
        saved = session.export_markdown(target_path)
        ui.success(f"Exported conversation to {saved.resolve()}")
        return CommandResult()

    if cmd == "/usage":
        ui.print_usage(session)
        return CommandResult()

    if cmd == "/multiline":
        text = ui.read_multiline()
        if not text:
            ui.info("Empty multi-line input cancelled.")
            return CommandResult()
        return CommandResult(action="prompt", prompt_text=text)

    if cmd == "/raw":
        new_val = _parse_bool_toggle(arg, not config.render_markdown)
        if new_val is None:
            ui.error("Usage: /raw [on|off]")
            return CommandResult()
        config.render_markdown = not new_val
        ui.success(
            f"Raw plain-text mode {'ON' if new_val else 'OFF (Markdown rendering enabled)'}."
        )
        return CommandResult()

    if cmd == "/key":
        if on_save_key is not None:
            on_save_key()
        else:
            ui.error("API key management is only available with the Gemini provider.")
        return CommandResult()

    ui.warning(f"Unknown command '{cmd}'. Type /help to see all commands.")
    return CommandResult()
