"""Offline metrics: success, steps, recovery, termination, Cohen's κ, seed variance."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.trace import group_episodes, load_traces  # noqa: E402


def cohen_kappa(y_true: list[bool], y_pred: list[bool]) -> float:
    """Cohen's κ for binary labels."""
    assert len(y_true) == len(y_pred)
    n = len(y_true)
    if n == 0:
        return float("nan")
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    tn = sum(1 for t, p in zip(y_true, y_pred) if (not t) and (not p))
    fp = sum(1 for t, p in zip(y_true, y_pred) if (not t) and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and (not p))
    po = (tp + tn) / n
    p_true = (tp + fn) / n
    p_pred = (tp + fp) / n
    pe = p_true * p_pred + (1 - p_true) * (1 - p_pred)
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)


def confusion(y_true: list[bool], y_pred: list[bool]) -> dict[str, int]:
    return {
        "tp": sum(1 for t, p in zip(y_true, y_pred) if t and p),
        "tn": sum(1 for t, p in zip(y_true, y_pred) if (not t) and (not p)),
        "fp": sum(1 for t, p in zip(y_true, y_pred) if (not t) and p),
        "fn": sum(1 for t, p in zip(y_true, y_pred) if t and (not p)),
    }


def load_human_labels(path: str | Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Index human labels by (task_id, run_idx)."""
    path = Path(path)
    out: dict[tuple[str, int], dict[str, Any]] = {}
    if not path.exists():
        return out
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (row["task_id"], int(row["run_idx"]))
            passed = str(row.get("human_pass", "")).strip().lower() in {"1", "y", "yes", "true", "pass"}
            out[key] = {
                "human_pass": passed,
                "notes": row.get("notes", ""),
                "episode_id": row.get("episode_id", ""),
                "tool_selection_ok": str(row.get("tool_selection_ok", "")).strip().lower()
                in {"1", "y", "yes", "true"},
                "termination_ok": str(row.get("termination_ok", "")).strip().lower()
                in {"1", "y", "yes", "true"},
            }
    return out


def episode_summary(steps: list[dict]) -> dict[str, Any]:
    terminal_rows = [s for s in steps if s.get("terminal_reason")]
    terminal = terminal_rows[-1] if terminal_rows else {}
    tool_steps = [s for s in steps if s.get("node") == "tools"]
    worker_steps = [s for s in steps if s.get("node") == "worker"]
    had_tool_error = any(s.get("tool_error") for s in tool_steps)
    judge_success = any(s.get("success_criteria_met") is True for s in steps)
    # Prefer explicit terminal evaluator success
    for s in reversed(steps):
        if s.get("node") == "evaluator" and s.get("success_criteria_met") is not None:
            judge_success = bool(s["success_criteria_met"])
            break
    return {
        "episode_id": steps[0].get("episode_id"),
        "task_id": steps[0].get("task_id"),
        "run_idx": steps[0].get("run_idx"),
        "temperature": steps[0].get("temperature"),
        "judge_variant": steps[0].get("judge_variant"),
        "n_steps": len(steps),
        "n_worker": len(worker_steps),
        "n_tool_calls": len(tool_steps),
        "had_tool_error": had_tool_error,
        "terminal_reason": terminal.get("terminal_reason"),
        "judge_success": judge_success,
        "tools_used": [s.get("tool_name") for s in tool_steps if s.get("tool_name")],
    }


def mean(xs: Iterable[float]) -> float:
    vals = list(xs)
    return sum(vals) / len(vals) if vals else float("nan")


def stdev(xs: Iterable[float]) -> float:
    vals = list(xs)
    if len(vals) < 2:
        return 0.0
    m = mean(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))


def compute_report(
    traces_path: str | Path,
    labels_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    rows = load_traces(traces_path)
    episodes = [episode_summary(steps) for steps in group_episodes(rows).values()]
    labels = load_human_labels(labels_path) if labels_path else {}

    # Attach human labels when present
    for ep in episodes:
        key = (ep["task_id"], int(ep["run_idx"]))
        if key in labels:
            ep["human_pass"] = labels[key]["human_pass"]
            ep["tool_selection_ok"] = labels[key].get("tool_selection_ok")
            ep["termination_ok"] = labels[key].get("termination_ok")

    labeled = [e for e in episodes if "human_pass" in e]
    y_true = [e["human_pass"] for e in labeled]
    y_pred = [bool(e["judge_success"]) for e in labeled]

    recovery_pool = [e for e in labeled if e["had_tool_error"]]
    recovery_rate = (
        mean(1.0 if e["human_pass"] else 0.0 for e in recovery_pool) if recovery_pool else None
    )

    # Termination breakdown (among labeled)
    term_counts: dict[str, int] = defaultdict(int)
    for e in labeled:
        term_counts[str(e.get("terminal_reason") or "unknown")] += 1

    # Seed variance: temp=0.7 runs only, success by task across run_idx
    temp07 = [e for e in episodes if float(e.get("temperature") or 0) == 0.7]
    by_task: dict[str, list[float]] = defaultdict(list)
    for e in temp07:
        # Prefer human label when available else judge
        score = float(e["human_pass"]) if "human_pass" in e else float(bool(e["judge_success"]))
        by_task[e["task_id"]].append(score)
    per_task_spread = {
        tid: {"mean": mean(scores), "stdev": stdev(scores), "n": len(scores)}
        for tid, scores in sorted(by_task.items())
    }
    overall_run_means = []
    run_ids = sorted({int(e["run_idx"]) for e in temp07})
    for rid in run_ids:
        subset = [e for e in temp07 if int(e["run_idx"]) == rid]
        scores = [
            float(e["human_pass"]) if "human_pass" in e else float(bool(e["judge_success"]))
            for e in subset
        ]
        if scores:
            overall_run_means.append(mean(scores))

    tool_sel = [e for e in labeled if e.get("tool_selection_ok") is not None]
    term_ok = [e for e in labeled if e.get("termination_ok") is not None]

    report = {
        "n_episodes": len(episodes),
        "n_labeled": len(labeled),
        "human_success_rate": mean(1.0 if e["human_pass"] else 0.0 for e in labeled)
        if labeled
        else None,
        "judge_success_rate_on_labeled": mean(1.0 if e["judge_success"] else 0.0 for e in labeled)
        if labeled
        else None,
        "judge_success_rate_all": mean(1.0 if e["judge_success"] else 0.0 for e in episodes)
        if episodes
        else None,
        "cohen_kappa": cohen_kappa(y_true, y_pred) if labeled else None,
        "confusion_matrix": confusion(y_true, y_pred) if labeled else None,
        "median_worker_steps": sorted(e["n_worker"] for e in episodes)[len(episodes) // 2]
        if episodes
        else None,
        "median_tool_calls": sorted(e["n_tool_calls"] for e in episodes)[len(episodes) // 2]
        if episodes
        else None,
        "recovery_rate": recovery_rate,
        "n_recovery_candidates": len(recovery_pool),
        "termination_breakdown": dict(term_counts),
        "tool_selection_correct_rate": mean(1.0 if e["tool_selection_ok"] else 0.0 for e in tool_sel)
        if tool_sel
        else None,
        "termination_correct_rate": mean(1.0 if e["termination_ok"] else 0.0 for e in term_ok)
        if term_ok
        else None,
        "seed_variance_temp07": {
            "per_task": per_task_spread,
            "run_means": overall_run_means,
            "run_means_stdev": stdev(overall_run_means) if overall_run_means else None,
        },
        "episodes": episodes,
    }
    return report


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Sidekick Evaluation Report",
        "",
        f"- Episodes traced: **{report['n_episodes']}**",
        f"- Human-labeled: **{report['n_labeled']}**",
        f"- Human success rate: **{report['human_success_rate']}**",
        f"- Judge success rate (labeled): **{report['judge_success_rate_on_labeled']}**",
        f"- Judge success rate (all): **{report['judge_success_rate_all']}**",
        f"- Cohen's κ (judge vs human): **{report['cohen_kappa']}**",
        f"- Confusion matrix: `{report['confusion_matrix']}`",
        f"- Median worker steps: **{report['median_worker_steps']}**",
        f"- Median tool calls: **{report['median_tool_calls']}**",
        f"- Recovery rate (tool_error → human pass): **{report['recovery_rate']}** "
        f"(n={report['n_recovery_candidates']})",
        f"- Tool-selection correctness (labeled): **{report['tool_selection_correct_rate']}**",
        f"- Termination correctness (labeled): **{report['termination_correct_rate']}**",
        f"- Termination breakdown: `{report['termination_breakdown']}`",
        f"- Temp=0.7 run-mean stdev: **{report['seed_variance_temp07']['run_means_stdev']}** "
        f"(run means={report['seed_variance_temp07']['run_means']})",
        "",
        "## Limitations",
        "",
        "- Web flakiness affects browsing tasks; recovery is scored, not discarded as noise.",
        "- κ requires human labels; until `results/human_labels.csv` is filled, κ is null.",
        "- Tool-selection correctness is human-labeled on a subset (automated precision cut from scope).",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Compute Sidekick eval metrics")
    p.add_argument(
        "--traces",
        default=str(ROOT / "results" / "traces" / "episodes.jsonl"),
    )
    p.add_argument(
        "--labels",
        default=str(ROOT / "results" / "human_labels.csv"),
    )
    p.add_argument(
        "--out",
        default=str(ROOT / "results" / "report.md"),
    )
    p.add_argument(
        "--json-out",
        default=str(ROOT / "results" / "metrics.json"),
    )
    args = p.parse_args(argv)

    labels = args.labels if Path(args.labels).exists() else None
    report = compute_report(args.traces, labels)
    md = render_markdown(report)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(md, encoding="utf-8")
    # Strip bulky episode list option for console; still write full JSON
    Path(args.json_out).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(md)
    print(f"\nWrote {args.out} and {args.json_out}")


if __name__ == "__main__":
    main()
