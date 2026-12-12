"""Start the local Lumen web application."""

from __future__ import annotations

import argparse

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Lumen in your browser.")
    parser.add_argument("--port", type=int, default=8000, help="Web port (default: 8000).")
    args = parser.parse_args()
    uvicorn.run("gemini_chat.web_app:app", host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
