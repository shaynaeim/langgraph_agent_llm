# LangGraph Sidekick

A **personal co-worker** agent built with [LangGraph](https://langchain-ai.github.io/langgraph/). It keeps working on your request until an evaluator decides the job is done, you need to answer a question, or it is stuck.

This repo also includes an **evaluation harness** that scores full trajectories (tool use, recovery, termination), measures judge–human agreement, and freezes failures into a regression suite.


## What it does

Sidekick is a **two-role LangGraph workflow**:

1. **Worker** — an LLM with tools that pursues your task against explicit **success criteria** you provide in the UI. It can browse the web (Playwright), search Google (Serper), read Wikipedia, run Python, read/write files under `sandbox/`, and send Pushover notifications.
2. **Evaluator** — a separate LLM with structured output that reviews the worker’s latest answer against the success criteria. It returns feedback, whether criteria are met, and whether more user input is required.

The graph loops **worker → tools → worker → evaluator** until the evaluator accepts the answer, asks for your input, or hits a **`max_steps`** cap (default 25). Conversation state is checkpointed in memory for the session.

The Gradio UI shows your message, the assistant’s reply, and the evaluator’s feedback on each turn.

```mermaid
flowchart LR
    START --> worker
    worker -->|tool calls| tools
    tools --> worker
    worker -->|final text| evaluator
    evaluator -->|retry| worker
    evaluator -->|done or need user or max_steps| END
```

## Prerequisites

- **Python** 3.12 (`>=3.12,<3.14`)
- **[uv](https://docs.astral.sh/uv/)** — `pip install uv`
- **Playwright Chromium** — installed once after `uv sync` (see below)
- **API keys** in `.env` at this project root:
  - `OPENAI_API_KEY` — required (worker and evaluator use `gpt-4o-mini`)
  - `SERPER_API_KEY` — required for the web search tool ([serper.dev](https://serper.dev))
  - `PUSHOVER_TOKEN`, `PUSHOVER_USER` — optional, for push notifications (disabled automatically during eval runs)

## Setup

From this directory:

```bash
cp .env.example .env
# Edit .env with your keys

uv sync --group dev
uv run playwright install chromium
```

## Run (interactive)

Start the Gradio app (opens in your browser by default):

```bash
uv run python app.py
```

1. Enter your **request** (e.g. “Find a highly rated Italian restaurant in NYC and write a short report to a file”).
2. Enter **success criteria** (e.g. “Report saved under sandbox/ with name, cuisine, and one menu highlight”).
3. Click **Go!** (or press Enter in either box).

Use **Reset** to start a fresh Sidekick instance and clear the chat. Files the agent creates land in `sandbox/`.

**Note:** The interactive UI launches a **visible** Chromium window (`headless=False`). Eval batch runs force headless mode. Close the app with Ctrl+C when finished so browser resources are released.

## Evaluation harness

The harness implements trajectory-level evaluation rather than final-answer-only scoring.

### Method

| Piece | Location | Role |
|-------|----------|------|
| Task set (14 tasks) | `eval/tasks.yaml` | Single-hop, multi-hop, file-write, and designed-fail episodes |
| Tracing | `eval/trace.py` | Append-only JSONL step records (tools, errors, latency, terminal reason) |
| Batch runner | `eval/runner.py` | Tasks × (3× temp 0.7 + 1× temp 0), concurrency, `--skip-completed` |
| Judges | `eval/judges.py` | **v1** blind+lenient (`[Tools use]`) vs **v2** trajectory-aware+strict |
| Human labels | `eval/label.py` | CLI for pass/fail, tool-selection, termination |
| Metrics | `eval/metrics.py` | Success gap, Cohen’s κ, recovery, termination, seed variance |
| Regression | `tests/test_regression.py` | Frozen failures + formatter/κ invariants |
| CI | `.github/workflows/eval.yml` | Pytest on prompt/graph/eval changes |

### Go / no-go (one episode)

```bash
uv run python -m eval.runner --task-ids wiki_ada_lovelace_birth --n-temp07 0 --concurrency 1
```

(Requires `OPENAI_API_KEY`; Wikipedia-only task avoids Serper if you omit search-heavy ids.)

### Full batch (Phase 5)

```bash
# Default judge is v2 (trajectory-aware / strict). Pushover disabled; browser headless.
uv run python -m eval.runner --skip-completed

# Optional: also run the original blind/lenient judge for comparison
uv run python -m eval.runner --judge v1_blind_lenient --out results/traces/episodes_v1.jsonl --skip-completed
```

### Label + analyze (Phases 6–7)

```bash
# Label temp=0 run + one temp=0.7 run (~24 episodes for 12 tasks × 2)
uv run python -m eval.label --temp 0.0
uv run python -m eval.label --temp 0.7 --run-idx 0

uv run python -m eval.metrics
# → results/report.md, results/metrics.json
```

### Regression suite (Phase 8)

```bash
uv run pytest tests/test_regression.py -q
```

Failures discovered in live runs should be copied into `tests/fixtures/` and asserted in `tests/test_regression.py` so prompt/model edits cannot silently revive them.

### What we measure

- **Tool-selection correctness** — human labels on trajectories (`tool_selection_ok`)
- **Recovery** — episodes with `tool_error=true` that still pass human criteria
- **Termination** — `success` / `needs_user` / `max_steps` / `error`, plus human `termination_ok`
- **Judge reliability** — Cohen’s κ and confusion matrix vs human labels (v1 vs v2 comparison when both traces exist)
- **Seed variance** — spread across the three temperature-0.7 runs

### Limitations

- Third-party site flakiness is real; recovery is a scored behaviour, not pure noise to discard.
- κ is only meaningful after human labels exist in `results/human_labels.csv`.
- Automated tool-precision scoring was intentionally cut; use the labeling CLI.
- Live batch cost/time depends on OpenAI + Serper quotas and Playwright stability.

## Project layout

| Path | Role |
|------|------|
| `app.py` | Gradio UI entry point |
| `sidekick.py` | LangGraph state, worker/evaluator nodes, graph compile, eval hooks |
| `sidekick_tools.py` | Playwright, Serper, Wikipedia, Python REPL, file tools, Pushover |
| `sandbox/` | Working directory for file read/write tools |
| `eval/` | Tasks, tracing, runner, judges, metrics, labeling CLI |
| `results/` | Traces, human labels, report artifacts |
| `tests/` | Offline regression suite + fixtures |
| `.github/workflows/eval.yml` | CI gate for harness/agent changes |

## Customize

- **Models** — change `model=` in `sidekick.py` / `eval.runner --model`.
- **Judge** — `judge_variant="v1_blind_lenient"` (default interactive) or `"v2_trajectory_strict"` (eval default).
- **Tools** — add or remove tools in `sidekick_tools.py` and ensure they are included in `other_tools()` / `playwright_tools()`.
- **Graph** — edit `build_graph()` in `sidekick.py` for different routing or extra nodes.
- **UI** — edit `app.py` (labels, theme, `inbrowser=True`).
- **Headless** — pass `headless=True` to `Sidekick`, or set `SIDEKICK_HEADLESS=1`.

## Troubleshooting

| Issue | What to try |
|-------|-------------|
| `OPENAI_API_KEY` errors | Set the key in `.env` and restart |
| Search tool fails | Set `SERPER_API_KEY` in `.env` |
| Playwright / browser errors | Run `uv run playwright install chromium` from this directory |
| `NotImplementedError` with asyncio | Run via `uv run python app.py` (not inside a Jupyter kernel) |
| Push notifications fail | Set `PUSHOVER_TOKEN` and `PUSHOVER_USER`, or ignore if you do not use that tool |
| Eval runner hangs / many browsers | Ensure headless (`SIDEKICK_HEADLESS=1`); lower `--concurrency` |
| Resume after crash | Re-run with `--skip-completed` |

## Links

- [LangGraph docs](https://langchain-ai.github.io/langgraph/)
- [LangChain tools](https://python.langchain.com/docs/integrations/tools/)
- [Google Serper API](https://serper.dev)
