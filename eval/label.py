"""Interactive CLI to human-label episode trajectories."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.trace import group_episodes, load_traces  # noqa: E402

FIELDNAMES = [
    "episode_id",
    "task_id",
    "run_idx",
    "temperature",
    "human_pass",
    "tool_selection_ok",
    "termination_ok",
    "notes",
]


def load_existing(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {row["episode_id"]: row for row in csv.DictReader(f)}


def print_episode(steps: list[dict[str, Any]], task_meta: dict[str, Any] | None = None) -> None:
    head = steps[0]
    print("=" * 72)
    print(f"episode_id={head.get('episode_id')}")
    print(f"task_id={head.get('task_id')}  run_idx={head.get('run_idx')}  temp={head.get('temperature')}")
    if task_meta:
        print(f"request: {task_meta.get('request')}")
        print(f"success_criteria: {task_meta.get('success_criteria')}")
        print(f"notes: {task_meta.get('notes')}")
    print("-" * 72)
    for s in steps:
        node = s.get("node")
        bit = f"[{s.get('step')}] {node}"
        if node == "worker" and s.get("tool_name"):
            bit += f" → call {s.get('tool_name')}({json.dumps(s.get('tool_args'), default=str)[:120]})"
        if node == "tools":
            err = " ERROR" if s.get("tool_error") else ""
            bit += f" {s.get('tool_name')}{err} → {str(s.get('tool_result'))[:200]}"
        if node == "evaluator":
            bit += (
                f" success={s.get('success_criteria_met')} need_user={s.get('user_input_needed')} "
                f"term={s.get('terminal_reason')}\n    feedback: {s.get('evaluator_feedback')}"
            )
        if s.get("assistant_content") and node == "worker" and not s.get("tool_name"):
            bit += f"\n    assistant: {s.get('assistant_content')[:300]}"
        if s.get("terminal_reason") and node != "evaluator":
            bit += f" terminal={s.get('terminal_reason')}"
        if s.get("error_message"):
            bit += f" ERROR={s.get('error_message')}"
        print(bit)
    print("=" * 72)


def ask_yn(prompt: str) -> str:
    while True:
        ans = input(f"{prompt} [y/n/s(kip)/q(uit)]: ").strip().lower()
        if ans in {"y", "n", "s", "q", "yes", "no"}:
            return ans[0]
        print("Please enter y, n, s, or q.")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Label Sidekick trajectories")
    p.add_argument("--traces", default=str(ROOT / "results" / "traces" / "episodes.jsonl"))
    p.add_argument("--out", default=str(ROOT / "results" / "human_labels.csv"))
    p.add_argument("--tasks", default=str(ROOT / "eval" / "tasks.yaml"))
    p.add_argument("--temp", type=float, default=None, help="Only label this temperature")
    p.add_argument("--run-idx", type=int, default=None, help="Only label this run_idx")
    args = p.parse_args(argv)

    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("PyYAML required: uv add pyyaml") from exc

    with open(args.tasks, encoding="utf-8") as f:
        task_by_id = {t["id"]: t for t in yaml.safe_load(f)["tasks"]}

    rows = load_traces(args.traces)
    episodes = group_episodes(rows)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_existing(out_path)

    # Deterministic order: task_id, run_idx
    ordered = sorted(
        episodes.values(),
        key=lambda steps: (steps[0].get("task_id", ""), int(steps[0].get("run_idx", 0))),
    )

    labeled = 0
    for steps in ordered:
        head = steps[0]
        eid = head["episode_id"]
        if eid in existing:
            continue
        if args.temp is not None and float(head.get("temperature", -1)) != args.temp:
            continue
        if args.run_idx is not None and int(head.get("run_idx", -1)) != args.run_idx:
            continue

        print_episode(steps, task_by_id.get(head["task_id"]))
        human = ask_yn("Pass against success criteria?")
        if human == "q":
            break
        if human == "s":
            continue
        tool_ok = ask_yn("Tool selection acceptable?")
        if tool_ok == "q":
            break
        if tool_ok == "s":
            continue
        term_ok = ask_yn("Termination decision acceptable?")
        if term_ok == "q":
            break
        if term_ok == "s":
            continue
        notes = input("Short note (why): ").strip()

        row = {
            "episode_id": eid,
            "task_id": head["task_id"],
            "run_idx": head["run_idx"],
            "temperature": head.get("temperature", ""),
            "human_pass": "y" if human == "y" else "n",
            "tool_selection_ok": "y" if tool_ok == "y" else "n",
            "termination_ok": "y" if term_ok == "y" else "n",
            "notes": notes,
        }
        write_header = not out_path.exists() or out_path.stat().st_size == 0
        with open(out_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        existing[eid] = row
        labeled += 1
        print(f"Saved ({labeled} this session).\n")

    print(f"Done. Labels file: {out_path}")


if __name__ == "__main__":
    main()
