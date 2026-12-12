"""Unit and integration tests for Gemini Terminal Chatbot."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from gemini_chat.attachments import load_attachment
from gemini_chat.client import GeminiAPIError, GeminiChatClient, StreamResult, format_api_error
from gemini_chat.commands import extract_inline_attachments, handle_command
from gemini_chat.config import ChatConfig
from gemini_chat.ollama_client import OllamaChatClient, search_web
from gemini_chat.session import ChatMessage, ChatSession, SourceCitation, TokenUsage
from gemini_chat.time_utils import current_datetime_answer, is_current_time_query
from gemini_chat.ui import TerminalUI


class TestConfigAndSession(unittest.TestCase):
    def test_model_alias_resolution(self) -> None:
        cfg = ChatConfig()
        self.assertEqual(cfg.resolve_model_name("flash"), "gemini-3.6-flash")
        self.assertEqual(cfg.resolve_model_name("flash-lite"), "gemini-3.5-flash-lite")
        self.assertEqual(cfg.resolve_model_name("gemini-3.5-flash"), "gemini-3.5-flash")

    def test_session_save_load_export_and_code_extraction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sessions_dir = Path(tmp) / "sessions"
            session = ChatSession(name="work session!", sessions_dir=sessions_dir)
            self.assertEqual(session.name, "work-session")

            session.add_user_message("Write hello world in Python", attachments=["notes.txt"])
            session.add_model_message(
                "Here you go:\n\n```python\nprint('hello')\n```\nDone.",
                model="gemini-2.5-flash",
                sources=[SourceCitation(title="Python Docs", url="https://docs.python.org")],
                usage=TokenUsage(input_tokens=10, output_tokens=20, total_tokens=30),
            )

            self.assertEqual(session.last_code_block(), "print('hello')")
            saved_path = session.save(metadata={"model": "gemini-2.5-flash", "mode": "coder"})
            self.assertTrue(saved_path.exists())

            loaded = ChatSession.load("work-session", sessions_dir=sessions_dir)
            self.assertEqual(len(loaded.messages), 2)
            self.assertEqual(loaded.total_usage.total_tokens, 30)
            self.assertEqual(loaded.messages[1].sources[0].url, "https://docs.python.org")

            listed = ChatSession.list_sessions(sessions_dir=sessions_dir)
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["name"], "work-session")

            md_path = Path(tmp) / "export.md"
            loaded.export_markdown(md_path)
            md_content = md_path.read_text(encoding="utf-8")
            self.assertIn("Python Docs", md_content)
            self.assertIn("print('hello')", md_content)

            last_user, last_model = loaded.pop_last_turn()
            self.assertIsNotNone(last_user)
            self.assertIsNotNone(last_model)
            self.assertEqual(len(loaded.messages), 0)
            self.assertEqual(loaded.total_usage.total_tokens, 0)

            self.assertTrue(ChatSession.delete_session("work-session", sessions_dir=sessions_dir))
            self.assertFalse(saved_path.exists())


class TestAttachments(unittest.TestCase):
    def test_load_text_and_binary_attachments_and_inline_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            py_file = Path(tmp) / "sample.py"
            py_file.write_text("x = 42\n", encoding="utf-8")

            img_file = Path(tmp) / "shot.png"
            img_file.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")

            item_text = load_attachment(py_file)
            self.assertFalse(item_text.is_binary)
            self.assertIn("x = 42", item_text.text_content or "")

            item_img = load_attachment(img_file)
            self.assertTrue(item_img.is_binary)
            self.assertEqual(item_img.mime_type, "image/png")

            prompt = f'Please inspect @"{py_file}" and contact user@example.com'
            cleaned, combined, warnings = extract_inline_attachments(prompt, [])
            self.assertEqual(warnings, [])
            self.assertEqual(len(combined), 1)
            self.assertIn("[attached file: sample.py]", cleaned)
            self.assertIn("user@example.com", cleaned)


class FakeChat:
    def __init__(self, chunks: list[object], fail_thinking_once: bool = False) -> None:
        self._chunks = chunks
        self._fail_thinking_once = fail_thinking_once

    def send_message_stream(self, parts: object) -> list[object]:
        if self._fail_thinking_once:
            raise RuntimeError("Invalid thinking_budget for this model")
        return self._chunks


class FakeClient:
    def __init__(self, chunks: list[object], fail_first_thinking: bool = False) -> None:
        self.chunks = chunks
        self.fail_first_thinking = fail_first_thinking
        self.calls: list[dict[str, object]] = []
        self.models = MagicMock()
        self.models.list.return_value = [
            SimpleNamespace(
                name="models/gemini-2.5-flash",
                display_name="Gemini 2.5 Flash",
                description="Fast model",
                supported_actions=["generateContent"],
            )
        ]

        outer = self

        class _Chats:
            def create(self, **kwargs: object) -> FakeChat:
                outer.calls.append(kwargs)
                should_fail = outer.fail_first_thinking and len(outer.calls) == 1
                return FakeChat(outer.chunks, fail_thinking_once=should_fail)

        self.chats = _Chats()


class TestGeminiClientAndCommands(unittest.TestCase):
    def test_streaming_thoughts_grounding_and_usage(self) -> None:
        chunk1 = SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[
                            SimpleNamespace(text="Checking facts...", thought=True),
                            SimpleNamespace(text="Hello ", thought=False),
                        ]
                    ),
                    grounding_metadata=None,
                )
            ],
            text=None,
            usage_metadata=None,
        )
        chunk2 = SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[SimpleNamespace(text="world!", thought=False)]
                    ),
                    grounding_metadata=SimpleNamespace(
                        web_search_queries=["hello world"],
                        grounding_chunks=[
                            SimpleNamespace(
                                web=SimpleNamespace(title="Example", uri="https://example.com")
                            )
                        ],
                    ),
                )
            ],
            text=None,
            usage_metadata=SimpleNamespace(
                prompt_token_count=12,
                candidates_token_count=8,
                thoughts_token_count=5,
                total_token_count=25,
            ),
        )

        fake_sdk = FakeClient([chunk1, chunk2])
        client = GeminiChatClient(api_key="test-key", client_factory=lambda _: fake_sdk)
        cfg = ChatConfig(web_search=True, thinking="low", show_thoughts=True)

        events = list(
            client.stream_turn(
                prompt="Hi",
                history_messages=[],
                config=cfg,
            )
        )
        kinds = [e.kind for e in events]
        self.assertEqual(kinds, ["thought", "text", "text", "done"])
        done = events[-1].result
        self.assertIsInstance(done, StreamResult)
        assert done is not None
        self.assertEqual(done.text, "Hello world!")
        self.assertEqual(done.thoughts, "Checking facts...")
        self.assertEqual(len(done.sources), 1)
        self.assertEqual(done.sources[0].url, "https://example.com")
        self.assertEqual(done.search_queries, ["hello world"])
        self.assertEqual(done.usage.total_tokens, 25)

    def test_thinking_config_fallback_retries_without_thinking(self) -> None:
        chunk = SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(parts=[SimpleNamespace(text="OK", thought=False)]),
                    grounding_metadata=None,
                )
            ],
            text="OK",
            usage_metadata=None,
        )
        fake_sdk = FakeClient([chunk], fail_first_thinking=True)
        client = GeminiChatClient(api_key="test-key", client_factory=lambda _: fake_sdk)
        cfg = ChatConfig(thinking="medium")

        events = list(client.stream_turn(prompt="Test", history_messages=[], config=cfg))
        self.assertEqual(len(fake_sdk.calls), 2)
        self.assertEqual(events[-1].result.text, "OK")  # type: ignore[union-attr]

    def test_error_formatting(self) -> None:
        self.assertIn("Invalid or unauthorized", format_api_error(RuntimeError("403 API_KEY_INVALID")))
        self.assertIn("Rate limit", format_api_error(RuntimeError("429 RESOURCE_EXHAUSTED")))

    def test_slash_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ui = TerminalUI(history_file=Path(tmp) / ".history")
            ui.console = MagicMock()
            cfg = ChatConfig()
            session = ChatSession(name="default", sessions_dir=Path(tmp) / "sessions")
            fake_sdk = FakeClient([])
            client = GeminiChatClient(api_key="test-key", client_factory=lambda _: fake_sdk)
            attachments = []

            handle_command("/model flash-lite", config=cfg, session=session, client=client, ui=ui, attachments=attachments)
            self.assertEqual(cfg.model, "gemini-3.5-flash-lite")

            handle_command("/web off", config=cfg, session=session, client=client, ui=ui, attachments=attachments)
            self.assertFalse(cfg.web_search)

            handle_command("/mode coder", config=cfg, session=session, client=client, ui=ui, attachments=attachments)
            self.assertEqual(cfg.mode, "coder")

            handle_command("/think high", config=cfg, session=session, client=client, ui=ui, attachments=attachments)
            self.assertEqual(cfg.thinking, "high")

            session.add_user_message("Q1")
            session.add_model_message("A1")
            res_retry = handle_command("/retry", config=cfg, session=session, client=client, ui=ui, attachments=attachments)
            self.assertEqual(res_retry.action, "retry")
            self.assertEqual(res_retry.prompt_text, "Q1")
            self.assertEqual(len(session.messages), 0)

            res_exit = handle_command("/exit", config=cfg, session=session, client=client, ui=ui, attachments=attachments)
            self.assertEqual(res_exit.action, "exit")

    def test_oneshot_run_app_with_mocked_client(self) -> None:
        chunk = SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(parts=[SimpleNamespace(text="42", thought=False)]),
                    grounding_metadata=None,
                )
            ],
            text="42",
            usage_metadata=SimpleNamespace(
                prompt_token_count=5,
                candidates_token_count=2,
                thoughts_token_count=0,
                total_token_count=7,
            ),
        )
        fake_sdk = FakeClient([chunk])

        with (
            patch("gemini_chat.app.load_api_key", return_value="test-key"),
            patch(
                "gemini_chat.app.GeminiChatClient",
                side_effect=lambda api_key=None, client_factory=None: GeminiChatClient(
                    api_key=api_key or "test-key",
                    client_factory=lambda _: fake_sdk,
                ),
            ),
            patch("sys.stdin", new=io.StringIO("")),
            patch("sys.stdout", new=io.StringIO()) as fake_out,
        ):
            from gemini_chat.app import run_app

            code = run_app(["--no-web", "--raw", "What is the answer?"])
            self.assertEqual(code, 0)
            self.assertIn("42", fake_out.getvalue())


class TestTerminalUI(unittest.TestCase):
    def test_first_run_provider_picker_can_select_ollama(self) -> None:
        ui = TerminalUI()
        ui.console = MagicMock()
        prompt = MagicMock()
        prompt.prompt.return_value = "2"

        with patch("gemini_chat.ui.PromptSession", return_value=prompt):
            self.assertEqual(ui.choose_provider(), "ollama")

    def test_toolbar_escapes_provider_values(self) -> None:
        ui = TerminalUI()
        config = ChatConfig(provider="ollama", model="<local-model>")
        session = ChatSession(name="my chat")

        toolbar = ui.build_bottom_toolbar(config, session, [])

        self.assertIn("&lt;local-model&gt;", toolbar.value)


class TestOllamaClient(unittest.TestCase):
    def test_current_time_queries_use_local_clock_without_model_or_search(self) -> None:
        fake = MagicMock()
        client = OllamaChatClient(
            model="llama3.2",
            client_factory=lambda _: fake,
            search_fn=MagicMock(side_effect=AssertionError("search should not run")),
        )

        events = list(
            client.stream_turn(
                prompt="What is the current date and time?",
                history_messages=[],
                config=ChatConfig(provider="ollama", model="llama3.2", web_search=True),
            )
        )

        self.assertIn("Current local date and time:", events[-1].result.text)  # type: ignore[union-attr]
        fake.chat.assert_not_called()

        gemini = GeminiChatClient.__new__(GeminiChatClient)
        gemini_events = list(
            gemini.stream_turn(
                prompt="What time is it now?",
                history_messages=[],
                config=ChatConfig(),
            )
        )
        self.assertIn(
            "Current local date and time:",
            gemini_events[-1].result.text,  # type: ignore[union-attr]
        )

    def test_clock_query_detection_and_timezone_formatting(self) -> None:
        self.assertTrue(is_current_time_query("What time is it now?"))
        self.assertTrue(is_current_time_query("What's today's date?"))
        self.assertFalse(is_current_time_query("What time is it in Tokyo?"))
        answer = current_datetime_answer(
            datetime(2026, 12, 12, 11, 20, 54, tzinfo=timezone.utc)
        )
        self.assertIn("Saturday, December 12, 2026 at 11:20:54 AM UTC", answer)

    def test_tavily_search_is_used_when_api_key_is_configured(self) -> None:
        payload = {
            "results": [
                {
                    "title": "Live result",
                    "url": "https://example.com/live",
                    "content": "Current source details",
                }
            ]
        }
        with (
            patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}),
            patch("gemini_chat.ollama_client.urlopen") as open_url,
        ):
            open_url.return_value.__enter__.return_value.read.return_value = json.dumps(
                payload
            ).encode("utf-8")
            results = search_web("latest science news")

        request = open_url.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.tavily.com/search")
        self.assertEqual(json.loads(request.data)["api_key"], "test-key")
        self.assertEqual(results[0]["snippet"], "Current source details")

    def test_web_search_grounds_arbitrary_prompt_before_single_generation(self) -> None:
        class FakeOllama:
            def __init__(self) -> None:
                self.calls: list[dict[str, object]] = []

            def chat(self, **kwargs: object) -> list[dict[str, object]]:
                self.calls.append(kwargs)
                return [
                    {
                        "message": {
                            "content": "Search-backed answer.",
                        },
                        "prompt_eval_count": 12,
                        "eval_count": 5,
                    }
                ]

        fake = FakeOllama()
        searched: list[str] = []

        def fake_search(query: str) -> list[dict[str, str]]:
            searched.append(query)
            return [
                {
                    "title": "News",
                    "url": "https://example.com/news",
                    "snippet": "Current information",
                }
            ]

        client = OllamaChatClient(
            model="llama3.2",
            client_factory=lambda _: fake,
            search_fn=fake_search,
        )
        cfg = ChatConfig(provider="ollama", model="llama3.2", web_search=True)
        prompt = "Explain how photosynthesis works"

        events = list(client.stream_turn(prompt=prompt, history_messages=[], config=cfg))

        result = events[-1].result
        self.assertEqual(result.text, "Search-backed answer.")  # type: ignore[union-attr]
        self.assertEqual(result.search_queries, [prompt])  # type: ignore[union-attr]
        self.assertEqual(result.sources[0].url, "https://example.com/news")  # type: ignore[union-attr]
        self.assertEqual(result.usage.total_tokens, 17)  # type: ignore[union-attr]
        self.assertEqual(searched, [prompt])
        self.assertEqual(len(fake.calls), 1)
        self.assertNotIn("tools", fake.calls[0])
        self.assertEqual(fake.calls[0]["keep_alive"], "10m")
        messages = fake.calls[0]["messages"]
        self.assertIn("Current information", messages[-1]["content"])  # type: ignore[index]
        self.assertEqual(events[0].kind, "status")

    def test_regular_prompt_skips_web_search_and_streams_immediately(self) -> None:
        class FakeOllama:
            def __init__(self) -> None:
                self.calls: list[dict[str, object]] = []

            def chat(self, **kwargs: object) -> list[dict[str, object]]:
                self.calls.append(kwargs)
                return [{"message": {"content": "Local answer."}}]

        fake = FakeOllama()
        searched: list[str] = []
        client = OllamaChatClient(
            model="llama3.2",
            client_factory=lambda _: fake,
            search_fn=lambda query: searched.append(query) or [],
        )
        cfg = ChatConfig(provider="ollama", model="llama3.2", web_search=False)
        events = list(client.stream_turn(prompt="Hello", history_messages=[], config=cfg))

        self.assertEqual(events[-1].result.text, "Local answer.")  # type: ignore[union-attr]
        self.assertEqual(searched, [])
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(fake.calls[0]["keep_alive"], "10m")

    def test_web_search_failure_is_reported_instead_of_guessing(self) -> None:
        class FakeOllama:
            def __init__(self) -> None:
                self.called = False

            def chat(self, **kwargs: object) -> list[dict[str, object]]:
                self.called = True
                return [{"message": {"content": "This should not be returned."}}]

        fake = FakeOllama()
        client = OllamaChatClient(
            model="llama3.2",
            client_factory=lambda _: fake,
            search_fn=lambda query: [],
        )
        config = ChatConfig(provider="ollama", model="llama3.2", web_search=True)

        with self.assertRaisesRegex(Exception, "Live web search returned no results"):
            list(
                client.stream_turn(
                    prompt="Explain how photosynthesis works",
                    history_messages=[],
                    config=config,
                )
            )
        self.assertFalse(fake.called)

    def test_history_is_limited_to_recent_messages_for_speed(self) -> None:
        class FakeOllama:
            def __init__(self) -> None:
                self.messages: list[dict[str, object]] = []

            def chat(self, **kwargs: object) -> list[dict[str, object]]:
                self.messages = kwargs["messages"]  # type: ignore[assignment]
                return [{"message": {"content": "Done."}}]

        fake = FakeOllama()
        client = OllamaChatClient(model="llama3.2", client_factory=lambda _: fake)
        history = [
            ChatMessage(role="user" if i % 2 == 0 else "model", text=f"message {i}")
            for i in range(20)
        ]
        config = ChatConfig(provider="ollama", model="llama3.2", web_search=False)

        list(client.stream_turn(prompt="Continue", history_messages=history, config=config))

        self.assertEqual(len(fake.messages), 10)  # system + 8 history + latest user
        self.assertEqual(fake.messages[1]["content"], "message 12")


if __name__ == "__main__":
    unittest.main()
