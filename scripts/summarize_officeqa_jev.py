"""Multi-metric summary of OfficeQA runs (baseline and Jev-controlled variants).

Usage:
    python scripts/summarize_officeqa_jev.py --baseline outputs/eval_officeqa_... \
        --run "[3,7,8]=outputs/eval_officeqa_jev_ctrl_..." [--json out.json]

Per run it reports task quality (EM, F1, paired change vs baseline), stability (runtime errors, items
without an answer, Jev call error rate, best-effort/fallback rates), cost (LLM and Jev calls and tokens),
efficiency (tool calls, empty and repeated tool results), time (per-item wall time, latency per call),
and decision quality where the final answer gives an independent check (gate precision/recall).
Runs recorded before cost logging was added report those sections as missing.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from skillopt.envs.officeqa.metrics import is_empty_observation, summarize  # noqa: E402


def _results_path(run_dir: str) -> str:
    direct = os.path.join(run_dir, "results.jsonl")
    if os.path.exists(direct):
        return direct
    found = sorted(glob.glob(os.path.join(run_dir, "**", "results.jsonl"), recursive=True))
    if not found:
        raise FileNotFoundError(f"no results.jsonl under {run_dir}")
    return found[0]


def _load(run_dir: str) -> tuple[dict[str, dict], str]:
    path = _results_path(run_dir)
    with open(path, encoding="utf-8") as f:
        return {str(r["id"]): r for r in map(json.loads, f)}, os.path.dirname(path)


def _json(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _tool_stats_from_conversation(conv) -> dict | None:
    """Recompute tool counts for runs recorded before ``tool_calls`` was a result field."""
    if not isinstance(conv, list):
        return None
    calls: list[tuple[str, bool]] = []
    for entry in conv:
        if entry.get("type") == "tool_call":  # baseline conversation format
            calls.append((str(entry.get("cmd")), is_empty_observation(str(entry.get("obs") or ""))))
        elif entry.get("role") == "assistant":  # chat-message format (Jev controller)
            for call in entry.get("tool_calls") or []:
                fn = call.get("function") or {}
                calls.append((f"{fn.get('name')}({fn.get('arguments')})", False))
        elif entry.get("role") == "tool" and calls:
            cmd, _ = calls[-1]
            calls[-1] = (cmd, is_empty_observation(str(entry.get("content") or "")))
    seen, repeated = set(), 0
    for cmd, _ in calls:
        repeated += cmd in seen
        seen.add(cmd)
    return {"tool_calls": len(calls), "empty_tool_results": sum(e for _, e in calls), "repeated_tool_calls": repeated}


def _gate(decisions: list[tuple[bool, bool]]) -> dict | None:
    """Precision/recall of a pass/fail gate against final correctness (passed, correct)."""
    if not decisions:
        return None
    passed = [c for p, c in decisions if p]
    correct = [p for p, c in decisions if c]
    return {
        "n": len(decisions),
        "pass_rate": len(passed) / len(decisions),
        "precision": sum(passed) / len(passed) if passed else None,  # P(correct | passed)
        "recall": sum(correct) / len(correct) if correct else None,  # P(passed | correct)
    }


def summarize_run(run_dir: str) -> dict:
    rows, base = _load(run_dir)
    for task_id, row in rows.items():
        if row.get("tool_calls") is None:
            stats = _tool_stats_from_conversation(_json(os.path.join(base, "predictions", task_id, "conversation.json")))
            if stats:
                row.update(stats)
    summary = summarize(list(rows.values()))

    # Jev decision records (absent for the baseline).
    traces = {i: _json(os.path.join(base, "predictions", i, "jev_trace.json")) for i in rows}
    traces = {i: t for i, t in traces.items() if isinstance(t, dict)}
    if traces:
        sufficiency, verification, recheck = [], [], []
        per_point_calls = {"#3": 0, "#6": 0, "#7": 0, "#8": 0, "#9": 0, "#10": 0}
        jev_errors = 0
        fallbacks: dict[str, int] = {}
        for i, t in traces.items():
            correct = bool(rows[i].get("hard"))
            per_point_calls["#3"] += bool(t.get("interpretation"))
            checks = t.get("sufficiency_checks") or []
            per_point_calls["#7"] += sum(1 for c in checks if c["decision"].get("probability") is not None)
            if checks:  # final evidence gate decision for the item
                sufficiency.append((bool(checks[-1]["decision"].get("sufficient")), correct))
            ver = t.get("verifications") or []
            per_point_calls["#8"] += len(ver)
            if ver:
                verification.append((bool(ver[0]["decision"].get("accepted")), correct))
            rc = t.get("rechecks") or []
            if rc:
                recheck.append(rc[0].get("status"))
            per_point_calls["#6"] += len(t.get("acquisitions") or [])
            per_point_calls["#9"] += len(t.get("recoveries") or [])
            per_point_calls["#10"] += len(t.get("terminations") or [])
            jev_errors += len(t.get("jev_errors") or [])
            for name in t.get("fallbacks") or []:
                fallbacks[name] = fallbacks.get(name, 0) + 1
        n = len(rows)
        summary["decisions"] = {
            "jev_decisions_by_point": per_point_calls,
            "jev_errors": jev_errors,
            "items_best_effort": fallbacks.get("best_effort_answer", 0) / n,
            "fallbacks": fallbacks,
            "sufficiency_gate_final": _gate(sufficiency),
            "verification_gate_first": _gate(verification),
            "code_recheck_first": {s: recheck.count(s) for s in sorted(set(recheck))} if recheck else None,
            "task_type_counts": _count(r.get("jev_task_type") for r in rows.values()),
        }
    return summary


def _count(values) -> dict:
    out: dict = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return out


def paired(run_dir: str, baseline_dir: str) -> dict:
    run, _ = _load(run_dir)
    base, _ = _load(baseline_dir)
    ids = [i for i in run if i in base]
    return {
        "pairs": len(ids),
        "run": sum(run[i]["hard"] for i in ids),
        "baseline": sum(base[i]["hard"] for i in ids),
        "gained": sum(bool(run[i]["hard"]) and not base[i]["hard"] for i in ids),
        "lost": sum(bool(base[i]["hard"]) and not run[i]["hard"] for i in ids),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--run", action="append", default=[], help="label=run_dir")
    parser.add_argument("--json", default="")
    args = parser.parse_args()
    report = {"baseline": summarize_run(args.baseline)}
    for spec in args.run:
        label, run_dir = spec.split("=", 1)
        report[label] = summarize_run(run_dir)
        report[label]["paired_vs_baseline"] = paired(run_dir, args.baseline)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
