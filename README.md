# Lumen

A full-featured, streaming terminal chatbot for Gemini or local Ollama models, built with `google-genai`, `ollama`, `rich`, and `prompt_toolkit`.

## Features

- **Real-time Streaming & Markdown Rendering**: Smooth live terminal streaming with syntax-highlighted code blocks, tables, lists, and clean formatting (`--raw` / `/raw` available for plain text).
- **Current Local Date & Time**: Directly answers clock questions from the computer's local clock and includes its timezone.
- **Live Web Search Grounding (Optional)**: Toggle Gemini's built-in Google Search tool (`/web on` / `--web`, requires search-grounding quota) to get up-to-date answers with clickable source citations.
- **Local Ollama Models**: Run supported models through a local Ollama server. Web search is on by default for Ollama so answers can use live sources; turn it off for model-only replies.
- **Adjustable Reasoning (`ThinkingConfig`)**: Control thinking budget (`/think off|low|medium|high|auto`) and optionally inspect Gemini's reasoning trace (`/thoughts on`).
- **Model Switching**: Switch between `flash`, `pro`, `flash-lite`, or any live model from `/models` mid-conversation without losing context.
- **Multimodal & Local File Attachments**: Attach code, logs, Markdown, CSV, JSON, PDFs, images, or audio via `/attach <path>`, `@path/to/file` inline in any message, or `-f <path>` from CLI. Ollama supports text and image attachments; Gemini supports the additional formats.
- **Persona Modes & Custom System Prompts**: Switch between `general`, `coder`, `teacher`, `writer`, and `concise`, or set your own with `/system`.
- **Session Persistence & Export**: Auto-saved sessions in `sessions/`, `/save`, `/load`, `/sessions`, `/new`, `/undo`, `/retry`, `/copy`, `/copy code`, and `/export chat.md`.
- **One-Shot & Pipe Mode**: Ask quick questions directly from PowerShell or pipe logs/files into it.

## Quick Start

1. **Install dependencies** (if not already installed):
   ```powershell
   pip install -r requirements.txt
   ```

2. **Run the chatbot**:
   ```powershell
   python main.py
   ```
   Or using the Windows launchers:
   ```powershell
   .\chat.ps1
   ```
   On first interactive launch, choose Gemini or Ollama. Gemini will guide you through setting up a key from [Google AI Studio](https://aistudio.google.com/apikey); Ollama uses models installed locally.

### Run the browser interface

The local website gives you a chat workspace in your browser while keeping model calls and saved sessions on your computer:

```powershell
python web.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Choose Gemini or Ollama in the model bar; Gemini uses `GEMINI_API_KEY` from `.env`, and Ollama must be installed and running locally. The server binds to localhost only by default; it is not configured for public internet hosting.

### Use Ollama

Install and start [Ollama](https://ollama.com/download), then pull a model:

```powershell
ollama pull llama3.2
```

Run Lumen with the local model and web search:

```powershell
python main.py --provider ollama --model llama3.2
```

Local Ollama does not require an API key. Web search is enabled by default for every Ollama prompt, and results appear as citations. To use the dedicated Tavily search API, get a key from [Tavily](https://tavily.com/) and add `TAVILY_API_KEY=...` to `.env`; without it, Lumen falls back to no-key DDGS search. Your search query is sent to whichever search service is active. Turn search off with `--no-web` or `/web off` for model-only replies. Tavily requests have a five-second timeout. For faster CPU inference, install and select a smaller model such as `llama3.2:1b`; speed still depends on your computer, and the first response can take longer while the model loads. Lumen limits context and output size and keeps the model warm for ten minutes between turns.

## CLI Usage

```powershell
# Interactive chat (resumes 'default' session)
python main.py

# Local Ollama with web search
python main.py --provider ollama --model llama3.2

# Start a fresh named session in coder mode with Pro model
python main.py -s my-project --new --mode coder -m pro

# One-shot question
python main.py "Explain Python asyncio event loops concisely"

# Analyze a file or piped output
python main.py -f main.py "Review this entry point for edge cases"
Get-Content app.log | python main.py "Summarize the root cause of errors"
```

## Key Interactive Commands

| Command | Action |
|---|---|
| `/help` | Show all commands and shortcuts |
| `/model <name>` | Switch model (`flash`, `pro`, `flash-lite`, or full ID) |
| `/models` | List available models from the active provider |
| `/web [on\|off]` | Toggle web search |
| `/think <level>` | Set thinking budget (`off`, `low`, `medium`, `high`, `auto`) |
| `/thoughts [on\|off]` | Show or hide reasoning trace |
| `/mode <name>` | Switch persona (`general`, `coder`, `teacher`, `writer`, `concise`) |
| `/attach <path>` | Stage a file (or mention `@path` inline in any prompt) |
| `/copy [code]` | Copy last answer or last code block to clipboard |
| `/retry` / `/undo` | Regenerate or undo the last exchange |
| `/save` / `/load` / `/sessions` | Manage saved conversations |
| `/export [file.md]` | Export chat to Markdown |
| `/multiline` | Multi-line input mode (or use `Esc+Enter` or `""" ... """`) |
| `/exit` | Save and exit |
