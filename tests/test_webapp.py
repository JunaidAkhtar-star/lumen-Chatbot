from __future__ import annotations

import asyncio
import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gemini_chat.client import StreamEvent, StreamResult
from gemini_chat.config import DEFAULT_MODEL
from gemini_chat.session import ChatSession, SourceCitation, TokenUsage
from gemini_chat.web_app import (
    ChatRequest,
    UploadedFile,
    _decode_attachments,
    chat,
    delete_session,
)


class FakeProvider:
    def __init__(self) -> None:
        self.config = None

    def stream_turn(self, **kwargs: object):
        self.config = kwargs["config"]
        yield StreamEvent(kind="status", delta="Starting local model…")
        yield StreamEvent(kind="text", delta="Hello from web.")
        yield StreamEvent(
            kind="done",
            result=StreamResult(
                text="Hello from web.",
                sources=[SourceCitation(title="Example", url="https://example.com")],
                usage=TokenUsage(input_tokens=2, output_tokens=4, total_tokens=6),
            ),
        )


class TestWebApp(unittest.TestCase):
    def test_ollama_defaults_to_web_search(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sessions_dir = Path(tmp)
            session = ChatSession("ollama-default-search", sessions_dir=sessions_dir)
            session.save()
            provider = FakeProvider()
            body = ChatRequest(
                session="ollama-default-search",
                prompt="What is happening today?",
                provider="ollama",
            )
            with (
                patch("gemini_chat.web_app.SESSIONS_DIR", sessions_dir),
                patch("gemini_chat.web_app._client", return_value=provider),
            ):
                response = chat(body)
                asyncio.run(self._collect(response.body_iterator))

            self.assertTrue(provider.config and provider.config.web_search)

    def test_delete_session_returns_empty_204_response(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sessions_dir = Path(tmp)
            session = ChatSession("web-delete-test", sessions_dir=sessions_dir)
            session.save()

            with patch("gemini_chat.web_app.SESSIONS_DIR", sessions_dir):
                response = delete_session("web-delete-test")

            self.assertEqual(response.status_code, 204)
            self.assertFalse(session.session_path().exists())

    def test_chat_endpoint_streams_and_persists_turn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sessions_dir = Path(tmp)
            session = ChatSession("web-test", sessions_dir=sessions_dir)
            session.save()
            body = ChatRequest(
                session="web-test",
                prompt="Say hello",
                provider="gemini",
            )
            with (
                patch("gemini_chat.web_app.SESSIONS_DIR", sessions_dir),
                patch("gemini_chat.web_app._client", return_value=FakeProvider()),
            ):
                response = chat(body)
                chunks = asyncio.run(self._collect(response.body_iterator))
                saved = ChatSession.load("web-test", sessions_dir=sessions_dir)

            stream = "".join(chunks)
            self.assertIn('event: status\ndata: {"message": "Starting local model…"}', stream)
            self.assertIn('event: delta\ndata: {"text": "Hello from web."}', stream)
            self.assertIn('"url": "https://example.com"', stream)
            self.assertEqual(len(saved.messages), 2)
            self.assertEqual(saved.messages[1].text, "Hello from web.")
            self.assertEqual(saved.messages[1].model, DEFAULT_MODEL)
            self.assertEqual(saved.metadata["provider"], "gemini")

    def test_web_upload_strips_paths_and_decodes_text(self) -> None:
        upload = UploadedFile(
            name="../../notes.txt",
            mime_type="text/plain",
            data_base64=base64.b64encode(b"hello").decode("ascii"),
        )

        [attachment] = _decode_attachments([upload], provider="ollama")

        self.assertEqual(attachment.display_name, "notes.txt")
        self.assertEqual(attachment.text_content, "hello")
        self.assertFalse(attachment.is_binary)

    def test_ollama_rejects_non_image_binary_uploads(self) -> None:
        upload = UploadedFile(
            name="notes.pdf",
            mime_type="application/pdf",
            data_base64=base64.b64encode(b"%PDF-1.0").decode("ascii"),
        )

        with self.assertRaisesRegex(Exception, "Ollama accepts image and text"):
            _decode_attachments([upload], provider="ollama")

    @staticmethod
    async def _collect(iterator):
        return [chunk async for chunk in iterator]


if __name__ == "__main__":
    unittest.main()
