# LangGraph Sidekick

A **personal co-worker** agent built with [LangGraph](https://langchain-ai.github.io/langgraph/). It keeps working on your request until an evaluator decides the job is done, you need to answer a question, or it is stuck.


## What it does

Sidekick is a **two-role LangGraph workflow**:

1. **Worker** — an LLM with tools that pursues your task against explicit **success criteria** you provide in the UI. It can browse the web (Playwright), search Google (Serper), read Wikipedia, run Python, read/write files under `sandbox/`, and send Pushover notifications.
2. **Evaluator** — a separate LLM with structured output that reviews the worker’s latest answer against the success criteria. It returns feedback, whether criteria are met, and whether more user input is required.

The graph loops **worker → tools → worker → evaluator** until the evaluator accepts the answer or asks for your input. Conversation state is checkpointed in memory for the session.

The Gradio UI shows your message, the assistant’s reply, and the evaluator’s feedback on each turn.

```mermaid
flowchart LR
    START --> worker
    worker -->|tool calls| tools
    tools --> worker
    worker -->|final text| evaluator
    evaluator -->|retry| worker
    evaluator -->|done or need user| END
```

## Prerequisites

- **Python** 3.12 (`>=3.12,<3.14`)
- **[uv](https://docs.astral.sh/uv/)** — `pip install uv`
- **Playwright Chromium** — installed once after `uv sync` (see below)
- **API keys** in `.env` at this project root:
  - `OPENAI_API_KEY` — required (worker and evaluator use `gpt-4o-mini`)
  - `SERPER_API_KEY` — required for the web search tool ([serper.dev](https://serper.dev))
  - `PUSHOVER_TOKEN`, `PUSHOVER_USER` — optional, for push notifications

## Setup

From this directory (`langgraph_agent/`):

```bash
cp .env.example .env
# Edit .env with your keys

uv sync
uv run playwright install chromium
```

## Run

Start the Gradio app (opens in your browser by default):

```bash
uv run python app.py
```

1. Enter your **request** (e.g. “Find a highly rated Italian restaurant in NYC and write a short report to a file”).
2. Enter **success criteria** (e.g. “Report saved under sandbox/ with name, cuisine, and one menu highlight”).
3. Click **Go!** (or press Enter in either box).

Use **Reset** to start a fresh Sidekick instance and clear the chat. Files the agent creates land in `sandbox/`.

**Note:** Playwright launches a visible Chromium window (`headless=False`) so you can see browsing. Close the app with Ctrl+C when finished so browser resources are released.

## Project layout

| File | Role |
|------|------|
| `app.py` | Gradio UI entry point |
| `sidekick.py` | LangGraph state, worker/evaluator nodes, graph compile |
| `sidekick_tools.py` | Playwright, Serper, Wikipedia, Python REPL, file tools, Pushover |
| `sandbox/` | Working directory for file read/write tools |

## Customize

- **Models** — change `model=` in `sidekick.py` (`worker` and `evaluator` LLMs).
- **Tools** — add or remove tools in `sidekick_tools.py` and ensure they are included in `other_tools()` / `playwright_tools()`.
- **Graph** — edit `build_graph()` in `sidekick.py` for different routing or extra nodes.
- **UI** — edit `app.py` (labels, theme, `inbrowser=True`).

## Troubleshooting

| Issue | What to try |
|-------|-------------|
| `OPENAI_API_KEY` errors | Set the key in `.env` and restart |
| Search tool fails | Set `SERPER_API_KEY` in `.env` |
| Playwright / browser errors | Run `uv run playwright install chromium` from this directory |
| `NotImplementedError` with asyncio | Run via `uv run python app.py` (not inside a Jupyter kernel) |
| Push notifications fail | Set `PUSHOVER_TOKEN` and `PUSHOVER_USER`, or ignore if you do not use that tool |

## Links

- [LangGraph docs](https://langchain-ai.github.io/langgraph/)
- [LangChain tools](https://python.langchain.com/docs/integrations/tools/)
- [Google Serper API](https://serper.dev)
