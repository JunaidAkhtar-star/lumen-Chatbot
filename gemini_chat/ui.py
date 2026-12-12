"""Terminal UI using Rich and prompt_toolkit for smooth streaming and input."""

from __future__ import annotations

import glob
import html
import os
import sys
from pathlib import Path
from typing import Iterable

from prompt_toolkit import PromptSession
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from .attachments import AttachmentItem
from .config import HISTORY_FILE, MODES, MODEL_DESCRIPTIONS, MODEL_PRESETS, ChatConfig
from .session import ChatSession, SourceCitation, TokenUsage

COMMAND_SPECS: dict[str, str] = {
    "/help": "Show all commands and shortcuts",
    "/model": "Switch model (e.g. /model pro, /model flash)",
    "/models": "List available models from the active provider",
    "/web": "Toggle web search (on/off)",
    "/think": "Set thinking budget (off|low|medium|high|auto)",
    "/thoughts": "Show/hide reasoning trace (on/off)",
    "/mode": "Switch persona (general|coder|teacher|writer|concise)",
    "/system": "Set custom system prompt or '/system reset'",
    "/temp": "Set temperature (0.0 - 2.0)",
    "/attach": "Attach a file (code, text, image, PDF) to next prompt",
    "/attachments": "View or clear staged attachments",
    "/copy": "Copy last answer ('/copy code' for last code block)",
    "/retry": "Regenerate the last response",
    "/undo": "Undo the last conversation turn",
    "/new": "Start a new chat session",
    "/clear": "Clear current conversation history",
    "/save": "Save current session (optional name)",
    "/load": "Load a saved session by name",
    "/sessions": "List saved sessions",
    "/delete": "Delete a saved session",
    "/export": "Export conversation to a Markdown file",
    "/usage": "Show token usage for this session",
    "/multiline": "Enter multi-line input (end with /end or Ctrl+D)",
    "/raw": "Toggle rich Markdown rendering vs raw text",
    "/key": "Set or update your Gemini API key",
    "/exit": "Save and exit the chatbot",
}


class ChatCompleter(Completer):
    """Autocompletes slash commands, arguments, and @file paths."""

    def get_completions(
        self, document: Document, complete_event: CompleteEvent
    ) -> Iterable[Completion]:
        text = document.text_before_cursor

        # Slash command completion at start of line
        if text.startswith("/") and " " not in text:
            for cmd, desc in COMMAND_SPECS.items():
                if cmd.startswith(text.lower()):
                    yield Completion(
                        cmd,
                        start_position=-len(text),
                        display=cmd,
                        display_meta=desc,
                    )
            return

        # Subcommand argument completions
        lower = text.lower()
        if lower.startswith("/model "):
            partial = text[7:]
            for alias, target in MODEL_PRESETS.items():
                if alias.startswith(partial.lower()):
                    yield Completion(
                        alias,
                        start_position=-len(partial),
                        display=alias,
                        display_meta=target,
                    )
            return

        if lower.startswith("/mode "):
            partial = text[6:]
            for mode_key, info in MODES.items():
                if mode_key.startswith(partial.lower()):
                    yield Completion(
                        mode_key,
                        start_position=-len(partial),
                        display=mode_key,
                        display_meta=info["label"],
                    )
            return

        if lower.startswith("/think "):
            partial = text[7:]
            for level in ("auto", "off", "low", "medium", "high"):
                if level.startswith(partial.lower()):
                    yield Completion(level, start_position=-len(partial))
            return

        if lower.startswith("/web ") or lower.startswith("/thoughts ") or lower.startswith("/raw "):
            partial = text.split(" ", 1)[1]
            for opt in ("on", "off"):
                if opt.startswith(partial.lower()):
                    yield Completion(opt, start_position=-len(partial))
            return

        # File path completion for /attach <path> or inline @<path>
        word = document.get_word_before_cursor(WORD=True)
        path_prefix: str | None = None
        replace_len = 0

        if lower.startswith("/attach "):
            path_prefix = text[8:]
            replace_len = len(path_prefix)
        elif word.startswith("@"):
            path_prefix = word[1:]
            replace_len = len(path_prefix)

        if path_prefix is not None:
            pattern = path_prefix + "*"
            for match in sorted(glob.glob(pattern))[:20]:
                display = match + ("/" if os.path.isdir(match) else "")
                yield Completion(
                    display,
                    start_position=-replace_len,
                    display=display,
                )


class TerminalUI:
    """Handles all terminal rendering, streaming previews, and interactive prompts."""

    def __init__(self, history_file: Path = HISTORY_FILE) -> None:
        self.console = Console()
        self.history_file = history_file
        self._prompt_session: PromptSession[str] | None = None

    def _get_prompt_session(self) -> PromptSession[str]:
        if self._prompt_session is not None:
            return self._prompt_session

        self.history_file.parent.mkdir(parents=True, exist_ok=True)
        kb = KeyBindings()

        @kb.add("escape", "enter")
        def _(event: object) -> None:
            event.current_buffer.insert_text("\n")  # type: ignore[attr-defined]

        self._prompt_session = PromptSession(
            history=FileHistory(str(self.history_file)),
            auto_suggest=AutoSuggestFromHistory(),
            completer=ChatCompleter(),
            complete_while_typing=True,
            key_bindings=kb,
            multiline=False,
        )
        return self._prompt_session

    def print_banner(self, config: ChatConfig, session: ChatSession) -> None:
        """Render a compact branded dashboard and the most useful next actions."""
        title = Text()
        title.append(" LUMEN ", style="bold bright_cyan")
        title.append("// ", style="dim")
        title.append("YOUR TERMINAL AI", style="bold white")

        status = Table.grid(padding=(0, 2))
        status.add_column(style="dim")
        status.add_column(style="bold white")
        status.add_column(style="dim")
        status.add_column(style="bold white")
        status.add_row(
            "PROVIDER",
            config.provider.upper(),
            "MODEL",
            config.model,
        )
        status.add_row(
            "PERSONA",
            config.mode,
            "WEB SEARCH",
            Text("ON" if config.web_search else "OFF",
                 style="bold green" if config.web_search else "dim"),
        )
        status.add_row(
            "SESSION",
            f"{session.name}  ·  {len(session.messages)} messages",
            "THINKING",
            config.thinking if config.provider == "gemini" else "managed by model",
        )

        actions = Text()
        actions.append("Start chatting", style="bold bright_white")
        actions.append("  ·  ", style="dim")
        actions.append("/help", style="bold cyan")
        actions.append(" commands", style="dim")
        actions.append("  ·  ", style="dim")
        actions.append("@path", style="bold yellow")
        actions.append(" attach a file", style="dim")
        actions.append("  ·  ", style="dim")
        actions.append("Esc+Enter", style="bold magenta")
        actions.append(" new line", style="dim")

        content = Group(status, Text(""), actions)
        self.console.print(
            Panel(
                content,
                title=title,
                border_style="cyan",
                box=box.ROUNDED,
                padding=(1, 2),
            )
        )

    def build_bottom_toolbar(
        self,
        config: ChatConfig,
        session: ChatSession,
        attachments: list[AttachmentItem],
    ) -> HTML:
        web = "ON" if config.web_search else "OFF"
        att_part = f" | Files: {len(attachments)}" if attachments else ""
        tok = f"{session.total_usage.total_tokens:,} tok" if session.total_usage.total_tokens else "0 tok"
        provider_model = html.escape(f"{config.provider}:{config.model}")
        mode = html.escape(config.mode)
        thinking = html.escape(
            config.thinking if config.provider == "gemini" else "model"
        )
        name = html.escape(session.name)
        return HTML(
            f" <b>{provider_model}</b> | persona:<b>{mode}</b> | "
            f"web:<b>{web}</b> | think:<b>{thinking}</b>{att_part} | "
            f"chat:<b>{name}</b> ({tok}) | <i>/help</i> "
        )

    def read_user_input(
        self,
        config: ChatConfig,
        session: ChatSession,
        attachments: list[AttachmentItem],
    ) -> str:
        """Read interactive prompt input with history, completion, and toolbar."""
        prompt_session = self._get_prompt_session()
        prompt_html = HTML("<ansibrightgreen><b>You &gt; </b></ansibrightgreen>")
        text = prompt_session.prompt(
            prompt_html,
            bottom_toolbar=lambda: self.build_bottom_toolbar(config, session, attachments),
        )
        # Support """ multi-line block delimiters seamlessly
        stripped = text.strip()
        if len(stripped) >= 6 and stripped.startswith('"""') and stripped.endswith('"""'):
            return stripped[3:-3].strip()
        if stripped.startswith('"""'):
            lines = [text[text.find('"""') + 3 :]]
            while True:
                next_line = prompt_session.prompt(HTML("<ansigray>... </ansigray>"))
                if next_line.rstrip().endswith('"""'):
                    tail = next_line.rstrip()[:-3]
                    if tail:
                        lines.append(tail)
                    break
                lines.append(next_line)
            return "\n".join(lines).strip()
        return text

    def read_multiline(self) -> str:
        """Read multi-line input until /end or Ctrl+D."""
        self.info("Multi-line mode: paste or type freely. Enter '/end' on a new line (or Ctrl+D) to send.")
        lines: list[str] = []
        prompt_session = self._get_prompt_session()
        while True:
            try:
                line = prompt_session.prompt(HTML("<ansigray>... </ansigray>"))
            except EOFError:
                break
            if line.strip() == "/end":
                break
            lines.append(line)
        return "\n".join(lines).strip()

    def prompt_api_key(self, first_run: bool = True) -> str | None:
        """Interactive masked prompt for entering a Gemini API key."""
        if first_run:
            self.console.print(
                Panel(
                    "[bold]Welcome to Lumen![/]\n\n"
                    "No [cyan]GEMINI_API_KEY[/] was found in your environment or [cyan].env[/].\n"
                    "1. Get a free API key from Google AI Studio: [link=https://aistudio.google.com/apikey]https://aistudio.google.com/apikey[/link]\n"
                    "2. Paste it below (input is hidden).",
                    title="[bold yellow]API Key Setup[/]",
                    border_style="yellow",
                    box=box.ROUNDED,
                )
            )
        prompt_session = PromptSession()
        try:
            key = prompt_session.prompt(
                HTML("<ansiyellow><b>Enter GEMINI_API_KEY: </b></ansiyellow>"),
                is_password=True,
            ).strip()
            return key or None
        except (KeyboardInterrupt, EOFError):
            return None

    def choose_provider(self) -> str:
        """Guide first-time interactive users to a cloud or local provider."""
        self.console.print(
            Panel(
                "[bold cyan]Choose how Lumen should answer[/]\n\n"
                "[bold]1  Gemini[/]  Cloud models; requires a Gemini API key.\n"
                "[bold]2  Ollama[/]  Local models; requires Ollama to be installed and running.\n\n"
                "[dim]You can change this later with CHAT_PROVIDER or --provider.[/]",
                title="[bold bright_cyan]FIRST-RUN SETUP[/]",
                border_style="cyan",
                box=box.ROUNDED,
                padding=(1, 2),
            )
        )
        prompt_session = PromptSession()
        while True:
            try:
                choice = prompt_session.prompt(
                    HTML("<ansicyan><b>Select provider [1/2] (default 1): </b></ansicyan>")
                ).strip()
            except (KeyboardInterrupt, EOFError):
                return "gemini"
            if choice in {"", "1"}:
                return "gemini"
            if choice == "2":
                return "ollama"
            self.warning("Choose 1 for Gemini or 2 for Ollama.")

    def ask_yes_no(self, question: str, default: bool = True) -> bool:
        suffix = "[Y/n]" if default else "[y/N]"
        try:
            ans = input(f"{question} {suffix}: ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            return default
        if not ans:
            return default
        return ans in {"y", "yes"}

    def info(self, message: str) -> None:
        self.console.print(f"[cyan]{message}[/]")

    def success(self, message: str) -> None:
        self.console.print(f"[green]{message}[/]")

    def warning(self, message: str) -> None:
        self.console.print(f"[yellow]{message}[/]")

    def error(self, message: str) -> None:
        self.console.print(f"[bold red]Error:[/] {message}")

    def print_help(self, provider: str = "gemini") -> None:
        """Show grouped commands and provider-aware starter hints."""
        categories = {
            "Getting started": (
                "/help",
                "/new",
                "/clear",
                "/retry",
                "/undo",
                "/multiline",
                "/exit",
            ),
            "Models & style": ("/model", "/models", "/mode", "/system", "/temp"),
            "Tools": ("/web", "/attach", "/attachments", "/copy", "/raw"),
            "Sessions": ("/save", "/load", "/sessions", "/delete", "/export", "/usage"),
        }
        if provider == "gemini":
            categories["Account"] = ("/key",)
        table = Table(
            title="LUMEN QUICK GUIDE",
            box=box.ROUNDED,
            border_style="cyan",
            show_header=True,
            header_style="bold white",
        )
        table.add_column("AREA", style="bold magenta", no_wrap=True)
        table.add_column("COMMAND", style="bold cyan", no_wrap=True)
        table.add_column("WHAT IT DOES", style="white")
        for category, commands in categories.items():
            for index, command in enumerate(commands):
                table.add_row(
                    category if index == 0 else "",
                    command,
                    COMMAND_SPECS[command],
                )
        self.console.print(table)

        if provider == "gemini":
            presets = Table(title="Gemini model shortcuts", box=box.SIMPLE)
            presets.add_column("Shortcut", style="bold magenta")
            presets.add_column("Model", style="green")
            presets.add_column("Best for", style="white")
            for alias in ("flash", "pro", "flash-lite"):
                model_id = MODEL_PRESETS[alias]
                presets.add_row(alias, model_id, MODEL_DESCRIPTIONS.get(model_id, ""))
            self.console.print(presets)
        else:
            self.console.print(
                "[dim]Ollama: use /models to see installed models, then /model <name> to switch.[/]"
            )
        self.console.print(
            Panel(
                "[bold]Try this:[/] ask a question, type [cyan]/web on[/] for current info, "
                "or include [yellow]@report.pdf[/] to attach a file.\n"
                "[dim]Tip: press Tab for command completion; Ctrl+C interrupts a response.[/]",
                border_style="dim",
                box=box.ROUNDED,
                padding=(0, 1),
            )
        )

    def print_models(
        self,
        models: list[dict[str, str]],
        active_model: str,
        provider: str = "gemini",
    ) -> None:
        table = Table(
            title=f"Available {provider.capitalize()} Models",
            box=box.ROUNDED,
            border_style="cyan",
        )
        table.add_column("Model ID", style="bold green")
        table.add_column("Display Name", style="white")
        table.add_column("Description", style="dim")
        for m in models:
            marker = " *" if m["name"] == active_model else ""
            table.add_row(m["name"] + marker, m["display_name"], m["description"][:80])
        self.console.print(table)

    def print_sessions(self, entries: list[dict[str, object]], active_name: str) -> None:
        if not entries:
            self.info("No saved sessions yet. Conversations auto-save or use /save <name>.")
            return
        table = Table(title="Saved Sessions", box=box.ROUNDED, border_style="yellow")
        table.add_column("Name", style="bold yellow")
        table.add_column("Messages", justify="right", style="cyan")
        table.add_column("Updated", style="dim")
        table.add_column("First Prompt", style="white")
        for entry in entries:
            name = str(entry["name"])
            label = f"{name} (active)" if name == active_name else name
            table.add_row(
                label,
                str(entry["messages"]),
                str(entry["updated_at"])[:19].replace("T", " "),
                str(entry["preview"]),
            )
        self.console.print(table)

    def print_usage(self, session: ChatSession) -> None:
        u = session.total_usage
        table = Table(title=f"Token Usage ({session.name})", box=box.ROUNDED, border_style="green")
        table.add_column("Metric", style="bold white")
        table.add_column("Tokens", justify="right", style="cyan")
        table.add_row("Input tokens", f"{u.input_tokens:,}")
        table.add_row("Output tokens", f"{u.output_tokens:,}")
        table.add_row("Thinking tokens", f"{u.thoughts_tokens:,}")
        table.add_row("Total tokens", f"{u.total_tokens:,}")
        self.console.print(table)

    def print_sources(self, sources: list[SourceCitation], queries: list[str]) -> None:
        if not sources and not queries:
            return
        lines: list[str] = []
        if queries:
            lines.append(f"[dim]Searched: {', '.join(queries)}[/]")
        for idx, src in enumerate(sources[:8], start=1):
            lines.append(f"[cyan]{idx}.[/] [link={src.url}]{src.title}[/link] [dim]({src.url})[/]")
        self.console.print(
            Panel(
                "\n".join(lines),
                title="[bold cyan]Web Sources[/]",
                border_style="cyan",
                box=box.ROUNDED,
                padding=(0, 1),
            )
        )

    def render_final_response(
        self,
        *,
        text: str,
        thoughts: str,
        sources: list[SourceCitation],
        search_queries: list[str],
        usage: TokenUsage,
        config: ChatConfig,
        interrupted: bool = False,
    ) -> None:
        """Print the completed assistant response cleanly into terminal history."""
        if config.show_thoughts and thoughts:
            self.console.print(
                Panel(
                    Text(thoughts, style="dim italic"),
                    title="[dim]Thinking Trace[/]",
                    border_style="dim",
                    box=box.ROUNDED,
                    padding=(0, 1),
                )
            )

        if text:
            self.console.print(
                Text(
                    f"\n{config.provider.capitalize()} ({config.model}):",
                    style="bold bright_blue",
                )
            )
            if config.render_markdown:
                self.console.print(Markdown(text))
            else:
                self.console.print(text, highlight=False)
        elif not interrupted:
            self.warning("(Empty response received from model.)")

        if interrupted:
            self.warning("[Generation interrupted]")

        self.print_sources(sources, search_queries)

        if usage.total_tokens:
            thought_part = f", {usage.thoughts_tokens:,} thinking" if usage.thoughts_tokens else ""
            self.console.print(
                f"[dim]tokens: {usage.input_tokens:,} in / {usage.output_tokens:,} out{thought_part}[/]"
            )

    def stream_with_live_preview(
        self,
        events: Iterable[object],
        config: ChatConfig,
    ) -> object:
        """Render live streaming feedback in terminal, then return final StreamResult."""
        if not config.render_markdown or not sys.stdout.isatty():
            # Plain streaming mode (best for piped output or /raw on)
            final_result = None
            printed_header = False
            for ev in events:
                kind = getattr(ev, "kind", "")
                if kind == "text":
                    if not printed_header:
                        sys.stdout.write(
                            f"\n{config.provider.capitalize()} ({config.model}):\n"
                        )
                        printed_header = True
                    sys.stdout.write(getattr(ev, "delta", ""))
                    sys.stdout.flush()
                elif kind == "done":
                    final_result = getattr(ev, "result", None)
            if printed_header:
                sys.stdout.write("\n")
                sys.stdout.flush()
            return final_result

        text_chunks: list[str] = []
        thought_chunks: list[str] = []
        final_result = None

        def _build_renderable() -> object:
            blocks: list[object] = []
            current_thoughts = "".join(thought_chunks)
            current_text = "".join(text_chunks)

            if not current_text and not current_thoughts:
                return Spinner("dots", text=" Thinking...", style="cyan")

            if config.show_thoughts and current_thoughts:
                preview = current_thoughts[-500:]
                blocks.append(
                    Panel(
                        Text(preview, style="dim italic"),
                        title="[dim]Reasoning...[/]",
                        border_style="dim",
                        box=box.ROUNDED,
                    )
                )
            elif current_thoughts and not current_text:
                blocks.append(Spinner("dots", text=" Reasoning...", style="magenta"))

            if current_text:
                # Keep preview bounded during live updates to avoid scrollback glitches on tall outputs
                max_height = max(10, self.console.size.height - 6)
                lines = current_text.splitlines()
                if len(lines) > max_height:
                    visible_text = "...\n" + "\n".join(lines[-max_height:])
                else:
                    visible_text = current_text
                blocks.append(
                    Text(
                        f"{config.provider.capitalize()} ({config.model}):",
                        style="bold bright_blue",
                    )
                )
                blocks.append(Markdown(visible_text))
                blocks.append(Spinner("dots", text=" streaming...", style="dim cyan"))

            return Group(*blocks)

        with Live(
            _build_renderable(),
            console=self.console,
            refresh_per_second=12,
            transient=True,
        ) as live:
            for ev in events:
                kind = getattr(ev, "kind", "")
                if kind == "thought":
                    thought_chunks.append(getattr(ev, "delta", ""))
                    live.update(_build_renderable())
                elif kind == "text":
                    text_chunks.append(getattr(ev, "delta", ""))
                    live.update(_build_renderable())
                elif kind == "done":
                    final_result = getattr(ev, "result", None)

        return final_result
