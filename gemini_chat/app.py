"""Main CLI and interactive REPL application for Lumen."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Callable, Sequence

from dotenv import load_dotenv

from .attachments import AttachmentItem, load_attachment
from .client import (
    ChatProviderError,
    GeminiAPIError,
    GeminiChatClient,
    StreamResult,
    load_api_key,
    save_api_key,
)
from .commands import extract_inline_attachments, handle_command
from .config import (
    DEFAULT_OLLAMA_MODEL,
    ENV_FILE,
    MODES,
    SESSIONS_DIR,
    THINKING_LEVELS,
    ChatConfig,
)
from .ollama_client import OllamaChatClient
from .session import ChatSession, sanitize_session_name
from .ui import TerminalUI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="lumen",
        description="Lumen — A terminal chatbot using Gemini or Ollama.",
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="Optional one-shot prompt. Omit to start interactive chat.",
    )
    parser.add_argument(
        "-m",
        "--model",
        help="Model name or alias (Gemini model ID or an installed Ollama model).",
    )
    parser.add_argument(
        "--provider",
        choices=("gemini", "ollama"),
        help="Model provider (defaults to CHAT_PROVIDER or gemini).",
    )
    parser.add_argument(
        "--mode",
        choices=list(MODES.keys()),
        help="Assistant persona mode.",
    )
    parser.add_argument(
        "--web",
        dest="web_search",
        action="store_true",
        default=None,
        help="Enable live web search.",
    )
    parser.add_argument(
        "--no-web",
        dest="web_search",
        action="store_false",
        help="Disable web search.",
    )
    parser.add_argument(
        "--think",
        choices=list(THINKING_LEVELS.keys()),
        help="Thinking budget level.",
    )
    parser.add_argument(
        "--thoughts",
        action="store_true",
        help="Display reasoning traces when available from the provider.",
    )
    parser.add_argument(
        "-f",
        "--file",
        action="append",
        default=[],
        help="Attach a local file (code, text, image, PDF). Repeatable.",
    )
    parser.add_argument(
        "-s",
        "--session",
        default="default",
        help="Session name to resume or create (default: default).",
    )
    parser.add_argument(
        "--new",
        action="store_true",
        help="Start fresh instead of resuming an existing session of the same name.",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Disable Markdown formatting and stream plain text.",
    )
    return parser.parse_args(argv)


def ensure_client(
    ui: TerminalUI,
    *,
    interactive: bool,
    provider: str = "gemini",
    model: str = DEFAULT_OLLAMA_MODEL,
    ollama_host: str = "http://localhost:11434",
    client_factory: Callable[[str], object] | None = None,
) -> GeminiChatClient | OllamaChatClient | None:
    """Resolve API key (with interactive onboarding if needed) and return a validated client."""
    if provider == "ollama":
        try:
            return OllamaChatClient(model=model, host=ollama_host)
        except ChatProviderError as exc:
            ui.error(str(exc))
            return None

    api_key = load_api_key(ENV_FILE)
    if api_key:
        try:
            return GeminiChatClient(api_key=api_key, client_factory=client_factory)
        except GeminiAPIError as exc:
            ui.error(str(exc))
            if not interactive:
                return None

    if not interactive:
        ui.error(
            "GEMINI_API_KEY not found. Set GEMINI_API_KEY in your environment or .env file."
        )
        return None

    first_run = api_key is None
    while True:
        entered = ui.prompt_api_key(first_run=first_run)
        if not entered:
            return None
        try:
            candidate = GeminiChatClient(api_key=entered, client_factory=client_factory)
            ui.info("Verifying API key with Gemini...")
            candidate.validate_key()
            if ui.ask_yes_no("Save this API key to local .env for future sessions?", default=True):
                path = save_api_key(entered, ENV_FILE)
                ui.success(f"Saved key to {path}.")
            return candidate
        except GeminiAPIError as exc:
            ui.error(str(exc))
            first_run = False


def execute_turn(
    *,
    prompt: str,
    client: GeminiChatClient | OllamaChatClient,
    session: ChatSession,
    config: ChatConfig,
    ui: TerminalUI,
    staged_attachments: list[AttachmentItem],
    interactive: bool = True,
) -> bool:
    """Send a prompt through the active provider, stream output, and record the turn."""
    cleaned_prompt, combined_attachments, warnings = extract_inline_attachments(
        prompt, staged_attachments
    )
    for warn in warnings:
        ui.warning(warn)

    if not cleaned_prompt and not combined_attachments:
        return True

    if not cleaned_prompt and combined_attachments:
        cleaned_prompt = "Please analyze the attached file(s)."

    attachment_names = [a.display_name for a in combined_attachments]
    history_snapshot = list(session.messages)

    try:
        events = client.stream_turn(
            prompt=cleaned_prompt,
            history_messages=history_snapshot,
            config=config,
            attachments=combined_attachments,
        )
        result = ui.stream_with_live_preview(events, config)
    except KeyboardInterrupt:
        ui.warning("\n[Cancelled before response started]")
        return False
    except ChatProviderError as exc:
        ui.error(str(exc))
        return False

    if not isinstance(result, StreamResult):
        return False

    if interactive and config.render_markdown and sys.stdout.isatty():
        ui.render_final_response(
            text=result.text,
            thoughts=result.thoughts,
            sources=result.sources,
            search_queries=result.search_queries,
            usage=result.usage,
            config=config,
            interrupted=result.interrupted,
        )
    else:
        if result.interrupted:
            ui.warning("[Generation interrupted]")
        if result.sources:
            ui.print_sources(result.sources, result.search_queries)

    if result.text or result.interrupted:
        session.add_user_message(cleaned_prompt, attachments=attachment_names)
        session.add_model_message(
            result.text or "[Interrupted before output]",
            thoughts=result.thoughts,
            model=config.model,
            sources=result.sources,
            search_queries=result.search_queries,
            usage=result.usage,
        )
        staged_attachments.clear()
        if config.auto_save and interactive:
            session.save(
                metadata={
                    "provider": config.provider,
                    "model": config.model,
                    "mode": config.mode,
                }
            )

    return True


def _load_or_create_session(session_name: str, *, force_new: bool) -> ChatSession:
    safe_name = sanitize_session_name(session_name)
    session_file = SESSIONS_DIR / f"{safe_name}.json"
    if not force_new and session_file.exists():
        try:
            return ChatSession.load(safe_name, sessions_dir=SESSIONS_DIR)
        except Exception:
            pass
    return ChatSession(name=safe_name, sessions_dir=SESSIONS_DIR)


def _read_piped_stdin() -> str:
    """Read piped stdin without blocking on idle/unclosed non-TTY handles."""
    try:
        if sys.stdin.isatty():
            return ""
        fd = sys.stdin.fileno()
    except Exception:
        return ""

    if os.name == "nt":
        try:
            import ctypes
            import msvcrt

            handle = msvcrt.get_osfhandle(fd)
            kernel32 = ctypes.windll.kernel32
            file_type = kernel32.GetFileType(handle)
            # 1 = FILE_TYPE_DISK (redirected file), 3 = FILE_TYPE_PIPE
            if file_type == 1:
                return sys.stdin.read().strip()
            if file_type == 3:
                avail = ctypes.c_ulong(0)
                ok = kernel32.PeekNamedPipe(
                    handle, None, 0, None, ctypes.byref(avail), None
                )
                if ok and avail.value > 0:
                    return sys.stdin.read().strip()
                return ""
            return ""
        except Exception:
            return ""

    try:
        import select

        ready, _, _ = select.select([sys.stdin], [], [], 0.05)
        if ready:
            return sys.stdin.read().strip()
    except Exception:
        pass
    return ""


def run_app(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    load_dotenv(dotenv_path=ENV_FILE, override=False)
    ui = TerminalUI()
    config = ChatConfig()
    if args.provider:
        config.provider = args.provider
    elif (
        not os.getenv("CHAT_PROVIDER")
        and not load_api_key(ENV_FILE)
        and not args.prompt
        and sys.stdin.isatty()
    ):
        config.provider = ui.choose_provider()

    if args.model:
        config.model = (
            args.model.strip()
            if config.provider == "ollama"
            else config.resolve_model_name(args.model)
        )
    elif config.provider == "ollama":
        config.model = DEFAULT_OLLAMA_MODEL
    if args.mode:
        config.mode = args.mode
    if args.web_search is not None:
        config.web_search = args.web_search
    elif config.provider == "ollama":
        config.web_search = True
    if args.think:
        config.thinking = args.think
    if args.thoughts:
        config.show_thoughts = True
    if args.raw:
        config.render_markdown = False
    config.session_name = sanitize_session_name(args.session)

    if config.provider not in {"gemini", "ollama"}:
        ui.error("CHAT_PROVIDER must be either 'gemini' or 'ollama'.")
        return 2

    # Load CLI file attachments
    staged_attachments: list[AttachmentItem] = []
    for fpath in args.file:
        try:
            staged_attachments.append(load_attachment(fpath))
        except Exception as exc:
            ui.error(str(exc))
            return 1

    # Check one-shot mode (CLI prompt args and/or piped stdin)
    stdin_text = _read_piped_stdin()

    cli_prompt = " ".join(args.prompt).strip()
    is_oneshot = bool(cli_prompt or stdin_text)

    client = ensure_client(
        ui,
        interactive=not is_oneshot,
        provider=config.provider,
        model=config.model,
        ollama_host=config.ollama_host,
    )
    if client is None:
        return 1

    if is_oneshot:
        combined = f"{cli_prompt}\n\n{stdin_text}".strip() if (cli_prompt and stdin_text) else (cli_prompt or stdin_text)
        temp_session = ChatSession(name="oneshot", sessions_dir=SESSIONS_DIR)
        config.auto_save = False
        ok = execute_turn(
            prompt=combined,
            client=client,
            session=temp_session,
            config=config,
            ui=ui,
            staged_attachments=staged_attachments,
            interactive=False,
        )
        return 0 if ok else 1

    session = _load_or_create_session(config.session_name, force_new=args.new)
    if (
        not args.model
        and session.metadata.get("provider", config.provider) == config.provider
        and session.metadata.get("model")
    ):
        config.model = str(session.metadata["model"])
    if not args.mode and session.metadata.get("mode") in MODES:
        config.mode = str(session.metadata["mode"])

    ui.print_banner(config, session)

    def _update_key() -> None:
        nonlocal client
        if config.provider != "gemini":
            ui.error("API key management is only available with the Gemini provider.")
            return
        new_key = ui.prompt_api_key(first_run=False)
        if not new_key:
            ui.info("API key unchanged.")
            return
        try:
            candidate = GeminiChatClient(api_key=new_key)
            ui.info("Verifying API key...")
            candidate.validate_key()
            save_api_key(new_key, ENV_FILE)
            client = candidate
            ui.success("API key updated and saved to .env.")
        except GeminiAPIError as exc:
            ui.error(str(exc))

    while True:
        try:
            user_input = ui.read_user_input(config, session, staged_attachments)
        except KeyboardInterrupt:
            ui.info("\nUse /exit (or Ctrl+D) to quit.")
            continue
        except EOFError:
            if config.auto_save and session.messages:
                session.save(
                    metadata={
                        "provider": config.provider,
                        "model": config.model,
                        "mode": config.mode,
                    }
                )
            ui.info("\nGoodbye!")
            break

        stripped = user_input.strip()
        if not stripped:
            continue

        if stripped.startswith("/"):
            cmd_res = handle_command(
                stripped,
                config=config,
                session=session,
                client=client,
                ui=ui,
                attachments=staged_attachments,
                on_save_key=_update_key if config.provider == "gemini" else None,
            )
            if cmd_res.action == "exit":
                ui.info("Goodbye!")
                break
            if cmd_res.action in {"retry", "prompt"} and cmd_res.prompt_text:
                execute_turn(
                    prompt=cmd_res.prompt_text,
                    client=client,
                    session=session,
                    config=config,
                    ui=ui,
                    staged_attachments=staged_attachments,
                    interactive=True,
                )
            continue

        execute_turn(
            prompt=stripped,
            client=client,
            session=session,
            config=config,
            ui=ui,
            staged_attachments=staged_attachments,
            interactive=True,
        )

    return 0
