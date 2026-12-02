"""Per-item cost, time and efficiency metrics for OfficeQA rollouts.

Task quality stays the original ``hard`` (exact match) / ``soft`` (token F1) fields. These helpers add
LLM and Jev usage, latency, wall time and tool-use counts, with the same field names for the baseline
and the Jev-controlled variants so runs can be compared directly.
"""
from __future__ import annotations

import json
import os
import statistics
import time


def new_cost() -> dict:
    return {
        "llm_calls": 0, "llm_prompt_tokens": 0, "llm_completion_tokens": 0, "llm_latency_s": 0.0,
        "jev_calls": 0, "jev_input_tokens": 0, "jev_output_tokens": 0, "jev_latency_s": 0.0,
        "jev_call_errors": 0,
    }


def add_llm(cost: dict, usage: dict | None, latency_s: float) -> None:
    usage = usage or {}
    cost["llm_calls"] += 1
    cost["llm_prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
    cost["llm_completion_tokens"] += int(usage.get("completion_tokens") or 0)
    cost["llm_latency_s"] += latency_s


def add_jev(cost: dict, usage: dict | None, latency_s: float, *, error: bool = False) -> None:
    usage = usage or {}
    cost["jev_calls"] += 1
    cost["jev_input_tokens"] += int(usage.get("input_tokens") or 0)
    cost["jev_output_tokens"] += int(usage.get("output_tokens") or 0)
    cost["jev_latency_s"] += latency_s
    cost["jev_call_errors"] += int(error)


def is_empty_observation(text: str) -> bool:
    """``[no matches]`` or a ``[... error ...]`` reply from the local document tools."""
    head = (text or "").strip()[:40].lower()
    return head.startswith("[no matches]") or (head.startswith("[") and "error" in head)


def tool_stats(calls: list[tuple[str, bool]]) -> dict:
    """``calls`` is a list of (tool command string, whether its result was empty)."""
    seen: set[str] = set()
    repeated = 0
    for cmd, _ in calls:
        repeated += cmd in seen
        seen.add(cmd)
    return {
        "tool_calls": len(calls),
        "empty_tool_results": sum(1 for _, empty in calls if empty),
        "repeated_tool_calls": repeated,
    }


def finalize(cost: dict, started: float) -> dict:
    return {
        **cost,
        "llm_total_tokens": cost["llm_prompt_tokens"] + cost["llm_completion_tokens"],
        "llm_latency_s": round(cost["llm_latency_s"], 3),
        "jev_latency_s": round(cost["jev_latency_s"], 3),
        "wall_time_s": round(time.monotonic() - started, 3),
    }


def _present(rows: list[dict], key: str) -> list[float]:
    return [r[key] for r in rows if r.get(key) is not None]


def _mean(values: list[float]):
    return statistics.mean(values) if values else None


def _percentile(values: list[float], q: float):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))]


def summarize(results: list[dict], *, batch_wall_time_s: float | None = None, workers: int | None = None) -> dict:
    """Run-level summary. Rows from older runs without cost fields are skipped in cost/time averages."""
    n = len(results)
    timed = [r for r in results if r.get("llm_calls") is not None]
    llm_calls = sum(r["llm_calls"] for r in timed)
    jev_calls = sum(r.get("jev_calls") or 0 for r in timed)
    tools = [r for r in results if r.get("tool_calls") is not None]
    tool_calls = sum(r["tool_calls"] for r in tools)
    return {
        "n_items": n,
        "n_items_with_cost": len(timed),
        "quality": {
            "em": sum(r.get("hard", 0) for r in results) / n if n else None,
            "f1": _mean([r.get("soft", 0.0) for r in results]),
            "correct": sum(r.get("hard", 0) for r in results),
        },
        "stability": {
            "runtime_error_items": sum(1 for r in results if str(r.get("fail_reason", "")).startswith("error")),
            "no_answer_items": sum(1 for r in results if not str(r.get("predicted_answer", "")).strip()),
            "jev_call_error_rate": (sum(r.get("jev_call_errors") or 0 for r in timed) / jev_calls) if jev_calls else None,
        },
        "cost_per_item": {
            "llm_calls": llm_calls / len(timed) if timed else None,
            "llm_prompt_tokens": _mean(_present(timed, "llm_prompt_tokens")),
            "llm_completion_tokens": _mean(_present(timed, "llm_completion_tokens")),
            "llm_total_tokens": _mean(_present(timed, "llm_total_tokens")),
            "jev_calls": jev_calls / len(timed) if timed else None,
            "jev_input_tokens": _mean([r.get("jev_input_tokens") or 0 for r in timed]) if timed else None,
            "jev_output_tokens": _mean([r.get("jev_output_tokens") or 0 for r in timed]) if timed else None,
        },
        "efficiency": {
            "tool_calls_per_item": tool_calls / len(tools) if tools else None,
            "empty_tool_result_rate": (sum(r["empty_tool_results"] for r in tools) / tool_calls) if tool_calls else None,
            "repeated_tool_calls_per_item": _mean(_present(tools, "repeated_tool_calls")),
        },
        "time": {
            # Items run independently in parallel threads, so per-item wall time is end-to-end latency.
            "item_wall_time_mean_s": _mean(_present(timed, "wall_time_s")),
            "item_wall_time_p50_s": _percentile(_present(timed, "wall_time_s"), 0.5),
            "item_wall_time_p95_s": _percentile(_present(timed, "wall_time_s"), 0.95),
            "llm_latency_per_call_s": (sum(_present(timed, "llm_latency_s")) / llm_calls) if llm_calls else None,
            "jev_latency_per_call_s": (sum(_present(timed, "jev_latency_s")) / jev_calls) if jev_calls else None,
            "batch_wall_time_s": batch_wall_time_s,
            "workers": workers,
        },
    }


def write_summary(out_dir: str, results: list[dict], *, batch_wall_time_s: float, workers: int) -> None:
    if not results:
        return
    with open(os.path.join(out_dir, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summarize(results, batch_wall_time_s=batch_wall_time_s, workers=workers), f,
                  ensure_ascii=False, indent=2)
