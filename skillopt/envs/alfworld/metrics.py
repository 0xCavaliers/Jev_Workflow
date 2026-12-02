"""Per-episode cost and efficiency metrics for ALFWorld rollouts.

Task quality stays the original ``hard``/``soft`` fields; this module only adds
token cost, timing and step-efficiency fields computed from the trajectory.
"""
from __future__ import annotations

import json
import os
import statistics

# ALFWorld's text engine answers inadmissible or no-op actions with this observation.
_NO_EFFECT_FEEDBACK = "nothing happens"
# Same order and labels as rollout.TASKS, so recovered rows group with live rows.
_TASKS = (
    "pick_and_place", "pick_two_obj_and_place", "look_at_obj_in_light", "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep", "pick_clean_then_place_in_recep",
)
_COST_FIELDS = (
    "llm_prompt_tokens", "llm_completion_tokens", "llm_total_tokens", "llm_calls", "llm_latency_s",
    "jev_input_tokens", "jev_output_tokens", "jev_calls", "jev_latency_s", "wall_time_s",
)


def trajectory_stats(conversation: list[dict]) -> dict:
    """Step-efficiency counts from one episode's step records."""
    actions = [str(step.get("action") or "").strip().lower() for step in conversation]
    goto = [a for a in actions if a.startswith("go to ")]
    visited: set[str] = set()
    revisits = 0
    for action in goto:
        revisits += action in visited
        visited.add(action)
    return {
        "n_steps": len(actions),
        "n_goto": len(goto),
        "n_unique_goto": len(visited),
        "revisit_goto": revisits,
        "revisit_rate": revisits / len(goto) if goto else 0.0,
        "repeated_actions": sum(1 for prev, cur in zip(actions, actions[1:]) if cur and cur == prev),
        "no_effect_actions": sum(
            1 for step in conversation
            if str(step.get("env_feedback") or "").strip().lower().startswith(_NO_EFFECT_FEEDBACK)
        ),
    }


def usage_tokens(usage: dict | None) -> tuple[int, int]:
    usage = usage or {}
    return int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)


def _mean(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[index]


def recover_results_from_conversations(batch, out_dir: str, existing: list[dict]) -> list[dict]:
    """Rebuild result rows for episodes whose conversation.json was saved but whose row was not.

    Success and step metrics come from the saved trajectory (reward 10 means won). Token and
    timing fields were never persisted for these episodes, so they are None and excluded
    from cost/time averages; rows are flagged ``recovered``.
    """
    done = {str(r.get("id")) for r in existing}
    ids = batch.result_ids or []
    items = batch.items or []
    gamefiles = batch.specific_gamefiles or []
    recovered = []
    for index, task_id in enumerate(ids):
        path = os.path.join(out_dir, "predictions", str(task_id), "conversation.json")
        if str(task_id) in done or not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            conversation = json.load(f)
        if not conversation:
            continue
        last = conversation[-1]
        won = bool(last.get("done")) and float(last.get("reward") or 0) >= 10
        item = items[index] if index < len(items) else {}
        gamefile = gamefiles[index] if index < len(gamefiles) else item.get("gamefile", "")
        task_type = next((t for t in _TASKS if t in gamefile), "other")
        recovered.append({
            "id": str(task_id),
            "hard": int(won),
            "soft": float(won),
            "n_turns": len(conversation),
            "fail_reason": "" if won else (
                "Episode ended without completing the task" if last.get("done") else "Timeout"),
            "agent_ok": True,
            "task_type": task_type,
            "gamefile": gamefile,
            "task_description": "",
            "instruction_type": task_type,
            **trajectory_stats(conversation),
            **{key: None for key in _COST_FIELDS},
            "recovered": True,
        })
    return recovered


def _present(results: list[dict], key: str) -> list[float]:
    return [r[key] for r in results if r.get(key) is not None]


def summarize(results: list[dict], *, batch_wall_time_s: float, workers: int) -> dict:
    """Run-level summary over result rows produced by ``run_alfworld_batch``.

    Cost/time averages skip rows recovered without token/timing data.
    """
    n = len(results)
    succeeded = [r for r in results if r.get("hard")]
    by_type: dict[str, list[dict]] = {}
    for row in results:
        by_type.setdefault(row.get("task_type", "other"), []).append(row)
    timed = [r for r in results if r.get("llm_calls") is not None]
    llm_calls = sum(r["llm_calls"] for r in timed)
    return {
        "n_tasks": n,
        "n_tasks_with_cost": len(timed),
        "success_rate": len(succeeded) / n if n else None,
        "success_rate_by_type": {
            t: {"n": len(rows), "success_rate": sum(r["hard"] for r in rows) / len(rows)}
            for t, rows in sorted(by_type.items())
        },
        "cost": {
            "llm_prompt_tokens_per_task": _mean(_present(results, "llm_prompt_tokens")),
            "llm_completion_tokens_per_task": _mean(_present(results, "llm_completion_tokens")),
            "llm_total_tokens_per_task": _mean(_present(results, "llm_total_tokens")),
            "llm_calls_per_task": _mean(_present(results, "llm_calls")),
            "jev_input_tokens_per_task": _mean(_present(results, "jev_input_tokens")),
            "jev_output_tokens_per_task": _mean(_present(results, "jev_output_tokens")),
            "jev_calls_per_task": _mean(_present(results, "jev_calls")),
            "llm_total_tokens_sum": sum(_present(results, "llm_total_tokens")),
            "jev_total_tokens_sum": sum(_present(results, "jev_input_tokens")) + sum(_present(results, "jev_output_tokens")),
        },
        "efficiency": {
            "steps_per_task": _mean([r["n_steps"] for r in results]),
            "steps_per_successful_task": _mean([r["n_steps"] for r in succeeded]),
            "revisit_rate": _mean([r["revisit_rate"] for r in results]),
            "repeated_actions_per_task": _mean([r["repeated_actions"] for r in results]),
            "no_effect_actions_per_task": _mean([r["no_effect_actions"] for r in results]),
        },
        "time": {
            # Episodes advance in lockstep, so per-episode wall time includes waiting for other
            # environments; LLM latency per call is the comparable per-decision timing.
            "llm_latency_per_call_s": sum(_present(results, "llm_latency_s")) / llm_calls if llm_calls else None,
            "episode_wall_time_mean_s": _mean(_present(results, "wall_time_s")),
            "episode_wall_time_p50_s": _percentile(_present(results, "wall_time_s"), 0.5),
            "episode_wall_time_p95_s": _percentile(_present(results, "wall_time_s"), 0.95),
            # Covers only the episodes run in the last (possibly resumed) invocation.
            "batch_wall_time_s": batch_wall_time_s,
            "workers": workers,
        },
    }
