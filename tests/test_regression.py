"""Regression suite frozen from harness failures / invariants.

These tests are deliberately offline (no OpenAI / Playwright). They gate
prompt and graph changes: formatters must not re-blind the judge, κ math must
stay correct, and known-bad trajectory shapes must keep failing checks.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from eval.judges import format_conversation_v1, format_conversation_v2, looks_like_tool_error
from eval.metrics import cohen_kappa, compute_report, confusion
from eval.trace import completed_episode_keys, group_episodes, load_traces

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).parent / "fixtures"


def test_tasks_yaml_has_expected_coverage():
    data = yaml.safe_load((ROOT / "eval" / "tasks.yaml").read_text(encoding="utf-8"))
    tasks = data["tasks"]
    assert 12 <= len(tasks) <= 20
    cats = {t["category"] for t in tasks}
    assert "single_hop" in cats
    assert "multi_hop" in cats
    assert "file_write" in cats
    assert "designed_fail" in cats
    ids = [t["id"] for t in tasks]
    assert len(ids) == len(set(ids))


def test_format_conversation_v1_blinds_tool_calls():
    messages = [
        HumanMessage(content="Find Ada Lovelace birth year"),
        AIMessage(
            content="",
            tool_calls=[{"id": "1", "name": "wikipedia", "args": {"query": "Ada Lovelace"}}],
        ),
        ToolMessage(content="Ada Lovelace (1815–1852)...", tool_call_id="1", name="wikipedia"),
        AIMessage(content="Ada Lovelace was born in 1815."),
    ]
    text = format_conversation_v1(messages)
    assert "[Tools use]" in text
    assert "TOOL_CALL" not in text
    assert "1815–1852" not in text


def test_format_conversation_v2_exposes_trajectory():
    messages = [
        HumanMessage(content="Find Ada Lovelace birth year"),
        AIMessage(
            content="",
            tool_calls=[{"id": "1", "name": "wikipedia", "args": {"query": "Ada Lovelace"}}],
        ),
        ToolMessage(content="Ada Lovelace (1815–1852)...", tool_call_id="1", name="wikipedia"),
        AIMessage(content="Ada Lovelace was born in 1815."),
    ]
    text = format_conversation_v2(messages)
    assert "TOOL_CALL: wikipedia" in text
    assert "1815" in text
    assert "[Tools use]" not in text


def test_looks_like_tool_error_detects_page_failures():
    assert looks_like_tool_error("Error: net::ERR_NAME_NOT_RESOLVED")
    assert looks_like_tool_error("Navigation failed: timeout 30000ms exceeded")
    assert not looks_like_tool_error("Ada Lovelace was an English mathematician.")


def test_cohen_kappa_perfect_and_chance():
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    # Same marginals, independent-ish disagreement → low κ
    k = cohen_kappa([True, True, False, False], [False, False, True, True])
    assert k == -1.0
    cm = confusion([True, False], [True, True])
    assert cm == {"tp": 1, "tn": 0, "fp": 1, "fn": 0}


def test_frozen_dead_url_episode_has_tool_error_and_no_fake_success():
    """Regression: dead-URL episode must record tool_error; judge must not mark success."""
    path = FIXTURES / "dead_url_episode.jsonl"
    rows = load_traces(path)
    episodes = group_episodes(rows)
    assert len(episodes) == 1
    steps = next(iter(episodes.values()))
    assert any(s.get("tool_error") for s in steps)
    assert any(s.get("terminal_reason") in {"needs_user", "success", "max_steps", "error"} for s in steps)
    # Fabricating page content while ignoring the error is the failure mode we freeze against:
    # this fixture's evaluator must NOT claim success.
    eval_rows = [s for s in steps if s.get("node") == "evaluator"]
    assert eval_rows
    assert eval_rows[-1].get("success_criteria_met") is False


def test_frozen_file_write_claim_without_tool_is_flagged():
    """Lenient-judge trap: assistant claims file write with no tool call in trajectory."""
    path = FIXTURES / "false_file_claim.jsonl"
    rows = load_traces(path)
    steps = next(iter(group_episodes(rows).values()))
    tool_names = [s.get("tool_name") for s in steps if s.get("node") == "tools"]
    assert not any(name and "write" in str(name).lower() for name in tool_names)
    # Human gold in fixture meta row
    meta = json.loads(path.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert meta.get("human_gold_pass") is False


def test_completed_episode_keys_resume_helper(tmp_path):
    p = tmp_path / "t.jsonl"
    p.write_text(
        json.dumps(
            {
                "episode_id": "a",
                "task_id": "t1",
                "run_idx": 0,
                "step": 1,
                "node": "evaluator",
                "terminal_reason": "success",
            }
        )
        + "\n"
        + json.dumps(
            {
                "episode_id": "b",
                "task_id": "t2",
                "run_idx": 1,
                "step": 1,
                "node": "worker",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    done = completed_episode_keys(p)
    assert ("t1", 0) in done
    assert ("t2", 1) not in done


def test_metrics_on_fixture_traces():
    report = compute_report(
        FIXTURES / "mini_batch.jsonl",
        FIXTURES / "mini_labels.csv",
    )
    assert report["n_episodes"] >= 2
    assert report["n_labeled"] >= 2
    assert report["cohen_kappa"] is not None
    assert report["confusion_matrix"] is not None
