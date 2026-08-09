"""Batch episode runner for the Sidekick evaluation harness."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import traceback
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

# Ensure project root is on path when run as `python -m eval.runner`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.trace import TraceWriter, completed_episode_keys, new_episode_id  # noqa: E402
from sidekick import Sidekick  # noqa: E402

load_dotenv(override=True)


def load_tasks(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return list(data["tasks"])


def build_run_plan(
    tasks: list[dict[str, Any]],
    *,
    n_temp07: int = 3,
    include_temp0: bool = True,
) -> list[tuple[dict, int, float]]:
    """Return (task, run_idx, temperature) triples.

    run_idx 0..n_temp07-1 → temperature 0.7
    run_idx n_temp07 → temperature 0.0 (if include_temp0)
    """
    plan: list[tuple[dict, int, float]] = []
    for task in tasks:
        for i in range(n_temp07):
            plan.append((task, i, 0.7))
        if include_temp0:
            plan.append((task, n_temp07, 0.0))
    return plan


async def run_one(
    *,
    task: dict[str, Any],
    run_idx: int,
    temperature: float,
    trace_path: Path,
    judge_variant: str,
    max_steps: int,
    model: str,
    semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    async with semaphore:
        episode_id = new_episode_id()
        writer = TraceWriter(trace_path)
        sidekick = Sidekick(
            headless=True,
            max_steps=max_steps,
            judge_variant=judge_variant,
            temperature=temperature,
            disable_push=True,
            tracer=writer,
            episode_id=episode_id,
            task_id=task["id"],
            run_idx=run_idx,
            model=model,
        )
        try:
            await sidekick.setup()
            result = await sidekick.run_episode(task["request"], task["success_criteria"])
            return {
                "task_id": task["id"],
                "run_idx": run_idx,
                "temperature": temperature,
                "episode_id": episode_id,
                "terminal_reason": result.get("terminal_reason"),
                "success_criteria_met": result.get("success_criteria_met"),
                "error": result.get("error"),
            }
        except Exception as exc:  # noqa: BLE001
            writer.write(
                {
                    "episode_id": episode_id,
                    "task_id": task["id"],
                    "run_idx": run_idx,
                    "temperature": temperature,
                    "step": 0,
                    "node": "worker",
                    "terminal_reason": "error",
                    "error_message": str(exc),
                    "traceback": traceback.format_exc()[-2000:],
                }
            )
            return {
                "task_id": task["id"],
                "run_idx": run_idx,
                "temperature": temperature,
                "episode_id": episode_id,
                "terminal_reason": "error",
                "success_criteria_met": False,
                "error": str(exc),
            }
        finally:
            try:
                sidekick.cleanup()
            except Exception:  # noqa: BLE001
                pass
            writer.close()


async def run_batch(args: argparse.Namespace) -> None:
    os.environ["SIDEKICK_HEADLESS"] = "1"
    tasks_path = Path(args.tasks)
    tasks = load_tasks(tasks_path)
    if args.task_ids:
        wanted = set(args.task_ids.split(","))
        tasks = [t for t in tasks if t["id"] in wanted]
        missing = wanted - {t["id"] for t in tasks}
        if missing:
            raise SystemExit(f"Unknown task ids: {sorted(missing)}")

    plan = build_run_plan(tasks, n_temp07=args.n_temp07, include_temp0=not args.no_temp0)
    trace_path = Path(args.out)
    trace_path.parent.mkdir(parents=True, exist_ok=True)

    done = completed_episode_keys(trace_path) if args.skip_completed else set()
    pending = [(t, i, temp) for (t, i, temp) in plan if (t["id"], i) not in done]

    print(f"Tasks: {len(tasks)} | Planned episodes: {len(plan)} | Pending: {len(pending)}")
    print(f"Traces → {trace_path}")
    print(f"Judge: {args.judge} | concurrency={args.concurrency} | max_steps={args.max_steps}")

    sem = asyncio.Semaphore(args.concurrency)
    coros = [
        run_one(
            task=task,
            run_idx=run_idx,
            temperature=temperature,
            trace_path=trace_path,
            judge_variant=args.judge,
            max_steps=args.max_steps,
            model=args.model,
            semaphore=sem,
        )
        for task, run_idx, temperature in pending
    ]

    results = []
    for coro in asyncio.as_completed(coros):
        result = await coro
        results.append(result)
        status = result.get("terminal_reason") or "unknown"
        err = f" err={result['error']}" if result.get("error") else ""
        print(
            f"✓ {result['task_id']} run={result['run_idx']} temp={result['temperature']} "
            f"→ {status}{err}"
        )

    successes = sum(1 for r in results if r.get("success_criteria_met"))
    print(f"\nFinished {len(results)} episodes. Judge success_criteria_met={successes}/{len(results)}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Sidekick evaluation batch")
    p.add_argument(
        "--tasks",
        default=str(ROOT / "eval" / "tasks.yaml"),
        help="Path to tasks YAML",
    )
    p.add_argument(
        "--out",
        default=str(ROOT / "results" / "traces" / "episodes.jsonl"),
        help="Append-only JSONL trace path",
    )
    p.add_argument("--judge", default="v2_trajectory_strict", choices=["v1_blind_lenient", "v2_trajectory_strict"])
    p.add_argument("--n-temp07", type=int, default=3, help="Number of temperature=0.7 runs per task")
    p.add_argument("--no-temp0", action="store_true", help="Skip the temperature=0 run")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=25)
    p.add_argument("--model", default="gpt-4o-mini")
    p.add_argument("--skip-completed", action="store_true", help="Resume: skip task/run pairs with terminal_reason")
    p.add_argument("--task-ids", default="", help="Comma-separated subset of task ids")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set. Copy .env.example to .env and add keys.")
    asyncio.run(run_batch(args))


if __name__ == "__main__":
    main()
