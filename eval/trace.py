"""Append-only JSONL trajectory tracing for Sidekick episodes."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


DEFAULT_RESULT_TRUNCATE = 2000


def truncate(text: Any, limit: int = DEFAULT_RESULT_TRUNCATE) -> str:
    s = "" if text is None else str(text)
    if len(s) <= limit:
        return s
    return s[: limit - 15] + "...[truncated]"


@dataclass
class StepRecord:
    episode_id: str
    task_id: str
    run_idx: int
    temperature: float
    step: int
    node: str  # worker | tools | evaluator
    tool_name: Optional[str] = None
    tool_args: Optional[dict] = None
    tool_result: Optional[str] = None
    tool_error: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    terminal_reason: Optional[str] = None  # success | needs_user | max_steps | error
    judge_variant: Optional[str] = None
    assistant_content: Optional[str] = None
    evaluator_feedback: Optional[str] = None
    success_criteria_met: Optional[bool] = None
    user_input_needed: Optional[bool] = None
    error_message: Optional[str] = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        if not d["extra"]:
            del d["extra"]
        return d


class TraceWriter:
    """Append-only JSONL writer; safe to resume mid-run."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = open(self.path, "a", encoding="utf-8")

    def write(self, record: StepRecord | dict) -> None:
        payload = record.to_dict() if isinstance(record, StepRecord) else record
        self._fp.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
        self._fp.flush()

    def close(self) -> None:
        if self._fp and not self._fp.closed:
            self._fp.close()

    def __enter__(self) -> "TraceWriter":
        return self

    def __exit__(self, *args) -> None:
        self.close()


def new_episode_id() -> str:
    return str(uuid.uuid4())


def completed_episode_keys(trace_path: str | Path) -> set[tuple[str, int]]:
    """Return (task_id, run_idx) pairs that already have a terminal record."""
    path = Path(trace_path)
    done: set[tuple[str, int]] = set()
    if not path.exists():
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("terminal_reason"):
                done.add((row["task_id"], int(row["run_idx"])))
    return done


def load_traces(trace_path: str | Path) -> list[dict]:
    path = Path(trace_path)
    rows: list[dict] = []
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def group_episodes(rows: list[dict]) -> dict[str, list[dict]]:
    """Group step rows by episode_id."""
    episodes: dict[str, list[dict]] = {}
    for row in rows:
        eid = row.get("episode_id", "unknown")
        episodes.setdefault(eid, []).append(row)
    for steps in episodes.values():
        steps.sort(key=lambda r: r.get("step", 0))
    return episodes


class TimingCallback:
    """Minimal latency/token capture around an LLM invoke."""

    def __init__(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.latency_ms = 0
        self._t0 = 0.0

    def start(self) -> None:
        self._t0 = time.perf_counter()

    def stop(self, response: Any = None) -> None:
        self.latency_ms = int((time.perf_counter() - self._t0) * 1000)
        usage = getattr(response, "usage_metadata", None) or {}
        if isinstance(usage, dict):
            self.prompt_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
            self.completion_tokens = int(
                usage.get("output_tokens") or usage.get("completion_tokens") or 0
            )
        else:
            meta = getattr(response, "response_metadata", None) or {}
            token_usage = meta.get("token_usage") or meta.get("usage") or {}
            self.prompt_tokens = int(token_usage.get("prompt_tokens") or 0)
            self.completion_tokens = int(token_usage.get("completion_tokens") or 0)
