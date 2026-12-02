"""Multi-metric summary of ALFWorld runs (baseline and Jev single-point replacements).

Usage:
    python scripts/summarize_alfworld_jev.py --baseline outputs/eval_alfworld_... \
        --run "#6=outputs/eval_alfworld_jev_ctrl_..." --run "#2=..." [--alfworld_data DIR] [--json out.json]

Per run it reports task quality (success rate, per task type, paired change vs baseline), stability
(API-error episodes, Jev error/fallback rate, coverage of the replaced decision), cost (LLM and Jev
tokens and calls), efficiency (steps, revisits, repeated / no-effect actions) and time (latency per
call), plus decision-quality measures where an independent check exists.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from skillopt.envs.alfworld_jev_ctrl.controller import held_object, last_action_failed  # noqa: E402

_MOVE_RE = re.compile(r"^(?:go to|open) ((\w+) \d+)")
_NO_EFFECT = "nothing happens"


def _load_rows(run_dir: str) -> dict[str, dict]:
    with open(os.path.join(run_dir, "results.jsonl"), encoding="utf-8") as f:
        return {row["id"]: row for row in map(json.loads, f)}


def _conversation(run_dir: str, task_id: str) -> list[dict]:
    with open(os.path.join(run_dir, "predictions", task_id, "conversation.json"), encoding="utf-8") as f:
        return json.load(f)


def _api_errors(conv: list[dict]) -> int:
    return sum(str(s.get("model_response") or "").startswith("<think>error") for s in conv)


def _target_object(row: dict, data_root: str) -> str:
    gamefile = row["gamefile"] if os.path.isabs(row["gamefile"]) else os.path.join(data_root, row["gamefile"])
    with open(os.path.join(os.path.dirname(gamefile), "traj_data.json"), encoding="utf-8") as f:
        return json.load(f)["pddl_params"]["object_target"].lower()


def _no_effect(step: dict) -> bool:
    return str(step.get("env_feedback") or "").strip().lower().startswith(_NO_EFFECT)


def _mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def _decision_class(conv: list[dict], k: int) -> str | None:
    """Which replaceable decision step ``k`` is, from the raw history (same rules as the controller)."""
    history, action = conv[:k], str(conv[k].get("action") or "").lower()
    if last_action_failed(history):
        return "recover"
    if held_object(history) is not None:
        return "hold"
    if action.startswith("take "):
        return "pickup"
    if _MOVE_RE.match(action):
        return "search"
    return None


def summarize_run(run_dir: str, data_root: str) -> dict:
    rows = _load_rows(run_dir)
    convs = {i: _conversation(run_dir, i) for i in rows}
    n = len(rows)
    by_type: dict[str, list[dict]] = {}
    for row in rows.values():
        by_type.setdefault(row["task_type"], []).append(row)
    timed = [r for r in rows.values() if r.get("llm_calls") is not None]
    succeeded = [r for r in rows.values() if r["hard"]]

    # Decision coverage and per-class step outcomes.
    coverage: dict[str, list[int]] = {}
    effect: dict[str, list[int]] = {}
    revisit_by_jev: list[int] = []
    revisit_by_llm: list[int] = []
    first_pick = {"right": 0, "wrong": 0, "none": 0}
    jev_take = {"target": 0, "other": 0}
    for task_id, conv in convs.items():
        target = _target_object(rows[task_id], data_root)
        visited: set[str] = set()
        picked_first = None
        for k, step in enumerate(conv):
            cls = _decision_class(conv, k)
            controller = step.get("controller") or {}
            by_jev = bool(controller.get("decision") and controller["decision"].get("action"))
            if cls:
                coverage.setdefault(cls, [0, 0])
                coverage[cls][0] += by_jev
                coverage[cls][1] += 1
                effect.setdefault(f"{cls}_{'jev' if by_jev else 'llm'}", []).append(0 if _no_effect(step) else 1)
            action = str(step.get("action") or "").lower()
            move = _MOVE_RE.match(action)
            if cls == "search" and move:
                (revisit_by_jev if by_jev else revisit_by_llm).append(int(move.group(1) in visited))
            if move:
                visited.add(move.group(1))
            if by_jev and controller.get("point") == 7:
                jev_take["target" if target in controller["decision"]["action"].replace(" ", "") else "other"] += 1
            if picked_first is None and "you pick up" in str(step.get("env_feedback") or "").lower():
                picked_first = "right" if target in action.replace(" ", "") else "wrong"
        first_pick[picked_first or "none"] += 1

    # Jev request/fallback accounting from the controller records.
    requests = fallbacks = jev_errors = 0
    for conv in convs.values():
        for step in conv:
            controller = step.get("controller")
            if controller:
                records = [controller]
                if controller.get("previous_controller"):
                    records.append(controller["previous_controller"])
                for record in records:
                    requests += 1
                    fallbacks += bool(record.get("fallback"))
                    jev_errors += str(record.get("fallback") or "").startswith("jev_error")
    type_rows = [r for r in rows.values() if "task_type_correct" in r]
    if type_rows:  # #3 decides once per episode, outside the step records
        requests += len(type_rows)
        failed = sum(1 for r in type_rows if r.get("task_type_fallback"))
        fallbacks += failed
        jev_errors += failed

    llm_calls = sum(r["llm_calls"] for r in timed)
    jev_calls = sum(r.get("jev_calls") or 0 for r in timed)
    summary = {
        "n_tasks": n,
        "n_tasks_with_cost": len(timed),
        "quality": {
            "success_rate": sum(r["hard"] for r in rows.values()) / n,
            "successes": sum(r["hard"] for r in rows.values()),
            "by_type": {t: f"{sum(r['hard'] for r in rs)}/{len(rs)}" for t, rs in sorted(by_type.items())},
        },
        "stability": {
            "api_error_episodes": sum(1 for c in convs.values() if _api_errors(c)),
            "api_error_steps": sum(_api_errors(c) for c in convs.values()),
            "jev_requests": requests,
            "jev_fallback_rate": fallbacks / requests if requests else None,
            "jev_error_rate": jev_errors / requests if requests else None,
        },
        "coverage_by_jev": {cls: f"{a}/{b}" for cls, (a, b) in sorted(coverage.items())},
        "cost_per_task": {
            "llm_calls": llm_calls / len(timed) if timed else None,
            "llm_prompt_tokens": _mean([r["llm_prompt_tokens"] for r in timed]),
            "llm_completion_tokens": _mean([r["llm_completion_tokens"] for r in timed]),
            "llm_total_tokens": _mean([r["llm_total_tokens"] for r in timed]),
            "jev_calls": jev_calls / len(timed) if timed else None,
            "jev_input_tokens": _mean([r.get("jev_input_tokens") or 0 for r in timed]),
            "jev_output_tokens": _mean([r.get("jev_output_tokens") or 0 for r in timed]),
        },
        "efficiency": {
            "steps_per_task": _mean([r["n_steps"] for r in rows.values()]),
            "steps_per_successful_task": _mean([r["n_steps"] for r in succeeded]),
            "revisit_rate": _mean([r["revisit_rate"] for r in rows.values()]),
            "repeated_actions_per_task": _mean([r["repeated_actions"] for r in rows.values()]),
            "no_effect_actions_per_task": _mean([r["no_effect_actions"] for r in rows.values()]),
        },
        "time": {
            "llm_latency_per_call_s": (sum(r["llm_latency_s"] for r in timed) / llm_calls) if llm_calls else None,
            "jev_latency_per_call_s": (sum(r.get("jev_latency_s") or 0 for r in timed) / jev_calls) if jev_calls else None,
        },
        "decisions": {
            "step_effect_rate": {k: round(sum(v) / len(v), 3) for k, v in sorted(effect.items()) if v},
            "search_revisit_rate_jev": _mean(revisit_by_jev),
            "search_revisit_rate_llm": _mean(revisit_by_llm),
            "first_pickup": first_pick,
            "jev_take_target_object": jev_take if sum(jev_take.values()) else None,
            "task_type_accuracy": (sum(1 for r in type_rows if r.get("task_type_correct")) / len(type_rows)
                                   if type_rows else None),
        },
    }
    return summary


def paired(run_dir: str, baseline_dir: str) -> dict:
    run, base = _load_rows(run_dir), _load_rows(baseline_dir)
    clean = [i for i in run if i in base
             and _api_errors(_conversation(run_dir, i)) <= 2 and _api_errors(_conversation(baseline_dir, i)) <= 2]
    return {
        "clean_pairs": len(clean),
        "run": sum(run[i]["hard"] for i in clean),
        "baseline": sum(base[i]["hard"] for i in clean),
        "gained": sum(run[i]["hard"] and not base[i]["hard"] for i in clean),
        "lost": sum(base[i]["hard"] and not run[i]["hard"] for i in clean),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--run", action="append", default=[], help="label=run_dir")
    parser.add_argument("--alfworld_data", default=os.environ.get("ALFWORLD_DATA", ""))
    parser.add_argument("--json", default="")
    args = parser.parse_args()
    report = {"baseline": summarize_run(args.baseline, args.alfworld_data)}
    for spec in args.run:
        label, run_dir = spec.split("=", 1)
        report[label] = summarize_run(run_dir, args.alfworld_data)
        report[label]["paired_vs_baseline"] = paired(run_dir, args.baseline)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
