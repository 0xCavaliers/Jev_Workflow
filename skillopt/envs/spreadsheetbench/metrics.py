"""Per-task cost, time, efficiency and output-diagnostic metrics for SpreadsheetBench codegen runs.

Task quality stays the original ``hard`` (all test cases pass) / ``soft`` (share of cases passed)
fields. These helpers add LLM usage, latency, wall time, code-execution counts, and
diagnostics of the predicted answer range read from the output workbook itself (empty cells,
formulas without cached values, cells unchanged from the input). Jev fields are reserved for
future replacements and remain zero in the baseline. The diagnostics never use the gold
workbook. Field names match the OfficeQA/ALFWorld metrics so runs can be compared the same way.
"""
from __future__ import annotations

import json
import os
import re
import statistics
import time
from contextlib import ExitStack

import openpyxl

from openpyxl.utils.cell import get_column_letter, range_boundaries

# Very large answer ranges are not scanned cell by cell.
_MAX_TARGET_CELLS = 20000


def new_cost() -> dict:
    return {
        "llm_calls": 0, "llm_call_errors": 0,
        "llm_prompt_tokens": 0, "llm_completion_tokens": 0, "llm_latency_s": 0.0,
        "jev_calls": 0, "jev_input_tokens": 0, "jev_output_tokens": 0, "jev_latency_s": 0.0,
        "jev_call_errors": 0,
        "exec_runs": 0, "exec_errors": 0, "exec_time_s": 0.0, "no_code_turns": 0,
    }


def add_llm(cost: dict | None, usage: dict | None, latency_s: float, *, error: bool = False) -> None:
    if cost is None:
        return
    usage = usage or {}
    cost["llm_calls"] += 1
    cost["llm_call_errors"] += int(error)
    cost["llm_prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
    cost["llm_completion_tokens"] += int(usage.get("completion_tokens") or 0)
    cost["llm_latency_s"] += latency_s


def add_exec(cost: dict | None, ok: bool, seconds: float) -> None:
    if cost is None:
        return
    cost["exec_runs"] += 1
    cost["exec_errors"] += int(not ok)
    cost["exec_time_s"] += seconds


def finalize(cost: dict, started: float) -> dict:
    return {
        **cost,
        "llm_total_tokens": cost["llm_prompt_tokens"] + cost["llm_completion_tokens"],
        "llm_latency_s": round(cost["llm_latency_s"], 3),
        "jev_latency_s": round(cost["jev_latency_s"], 3),
        "exec_time_s": round(cost["exec_time_s"], 3),
        "wall_time_s": round(time.monotonic() - started, 3),
    }


def _target_cells(answer_position: str, default_sheet: str) -> list[tuple[str, str]]:
    cells: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    # A sheet name may contain a comma or an escaped apostrophe.
    for part in re.split(r",(?=(?:[^']*'[^']*')*[^']*$)", answer_position or ""):
        part = part.strip()
        if not part:
            continue
        if "!" in part:
            sheet, rng = part.split("!", 1)
            sheet = sheet.strip().strip("'\"").replace("''", "'")
        else:
            sheet, rng = default_sheet, part
        c1, r1, c2, r2 = range_boundaries(rng.strip().strip("'\""))
        c1, c2 = 1 if c1 is None else c1, 16384 if c2 is None else c2
        r1, r2 = 1 if r1 is None else r1, 1048576 if r2 is None else r2
        if not (1 <= c1 <= c2 <= 16384 and 1 <= r1 <= r2 <= 1048576):
            raise ValueError("Invalid target range")
        for col in range(c1, c2 + 1):
            for row in range(r1, r2 + 1):
                cell = (sheet, f"{get_column_letter(col)}{row}")
                if cell in seen:
                    continue
                seen.add(cell)
                cells.append(cell)
                if len(cells) > _MAX_TARGET_CELLS:
                    return cells
    return cells


def target_stats(input_path: str, pred_path: str, answer_position: str) -> dict:
    """Diagnostics of the answer range in the predicted workbook (no gold values used).

    - ``target_empty_cells``: cells whose computed value is empty (None / "").
    - ``target_formula_cells``: cells holding a formula, including formulas with valid caches.
    - ``target_uncached_formula_cells``: formulas without a cached value. Merely having a formula
      does not imply an incorrect answer.
    - ``target_unchanged_cells``: cells whose value equals the input workbook's value.
    """
    empty = {"target_cells": None, "target_empty_cells": None, "target_formula_cells": None,
             "target_uncached_formula_cells": None,
             "target_unchanged_cells": None, "target_missing_sheet": None,
             "target_diagnostics_status": "unavailable"}
    if not answer_position or not os.path.exists(pred_path):
        return empty
    try:
        with ExitStack() as stack:
            def load(path, data_only):
                wb = openpyxl.load_workbook(path, data_only=data_only)
                stack.callback(wb.close)
                return wb

            wb_input = load(input_path, False)
            cells = _target_cells(answer_position, wb_input.sheetnames[0])
            if not cells:
                return empty
            if len(cells) > _MAX_TARGET_CELLS:
                return {**empty, "target_diagnostics_status": "range_too_large"}
            wb_values = load(pred_path, True)
            wb_formulas = load(pred_path, False)
            n_empty = n_formula = n_uncached = n_unchanged = 0
            missing = False
            for sheet, name in cells:
                if sheet not in wb_values.sheetnames:
                    missing = True
                    n_empty += 1
                    continue
                value = wb_values[sheet][name].value
                raw = wb_formulas[sheet][name]
                formula = raw.data_type == "f"
                n_empty += value is None or value == ""
                n_formula += formula
                n_uncached += formula and value is None
                before = wb_input[sheet][name].value if sheet in wb_input.sheetnames else None
                n_unchanged += raw.value == before
            return {"target_cells": len(cells), "target_empty_cells": n_empty, "target_formula_cells": n_formula,
                    "target_uncached_formula_cells": n_uncached,
                    "target_unchanged_cells": n_unchanged, "target_missing_sheet": missing,
                    "target_diagnostics_status": "complete"}
    except Exception:  # noqa: BLE001 - optional diagnostics must never change task scores
        return {**empty, "target_diagnostics_status": "error"}


def _present(rows: list[dict], key: str) -> list[float]:
    return [r[key] for r in rows if r.get(key) is not None]


def _mean(values):
    return statistics.mean(values) if values else None


def _percentile(values, q: float):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))]


def fail_category(row: dict) -> str:
    """Coarse failure class from the result row (for the run summary)."""
    if row.get("hard"):
        return "pass"
    reason = str(row.get("fail_reason") or "")
    if row.get("phase") == "timeout" or reason.startswith("task-timeout"):
        return "timeout"
    if reason.startswith(("llm-call-failed", "unexpected", "agent-error")):
        return "llm_or_runtime_error"
    if reason.startswith("empty-code-block"):
        return "no_code"
    if reason.startswith(("exec-error", "output-not-found", "no-solution-py")):
        return "exec_error"
    if reason == "no-test-cases":
        return "missing_input"
    if row.get("target_uncached_formula_cells"):
        return "wrong_formula_left_in_target"
    if row.get("target_cells") and row.get("target_empty_cells") == row.get("target_cells"):
        return "wrong_target_empty"
    return "wrong_values"


def summarize(results: list[dict], *, batch_wall_time_s: float | None = None, workers: int | None = None) -> dict:
    n = len(results)
    timed = [r for r in results if r.get("llm_calls") is not None]
    llm_calls = sum(r["llm_calls"] for r in timed)
    jev_calls = sum(r.get("jev_calls") or 0 for r in timed)
    exec_runs = sum(r.get("exec_runs") or 0 for r in timed)
    with_target = [r for r in results if r.get("target_cells")
                   and r.get("target_empty_cells") is not None]
    by_type: dict[str, list[dict]] = {}
    for r in results:
        by_type.setdefault(r.get("task_type", "other"), []).append(r)
    cats: dict[str, int] = {}
    for r in results:
        c = fail_category(r)
        cats[c] = cats.get(c, 0) + 1
    return {
        "n_tasks": n,
        "n_tasks_with_cost": len(timed),
        "quality": {
            "hard": sum(r.get("hard", 0) for r in results) / n if n else None,
            "soft": _mean([r.get("soft", 0.0) for r in results]),
            "successes": sum(r.get("hard", 0) for r in results),
            "by_type": {t: f"{sum(x.get('hard', 0) for x in rs)}/{len(rs)}" for t, rs in sorted(by_type.items())},
            "outcome_categories": dict(sorted(cats.items())),
        },
        "stability": {
            "timeouts": cats.get("timeout", 0),
            "llm_or_runtime_errors": cats.get("llm_or_runtime_error", 0),
            "llm_call_errors": sum(r.get("llm_call_errors", 0) for r in timed),
            "jev_call_error_rate": (sum(r.get("jev_call_errors") or 0 for r in timed) / jev_calls) if jev_calls else None,
        },
        "cost_per_task": {
            "llm_calls": llm_calls / len(timed) if timed else None,
            "llm_prompt_tokens": _mean(_present(timed, "llm_prompt_tokens")),
            "llm_completion_tokens": _mean(_present(timed, "llm_completion_tokens")),
            "llm_total_tokens": _mean(_present(timed, "llm_total_tokens")),
            "jev_calls": jev_calls / len(timed) if timed else None,
            "jev_input_tokens": _mean([r.get("jev_input_tokens") or 0 for r in timed]) if timed else None,
            "jev_output_tokens": _mean([r.get("jev_output_tokens") or 0 for r in timed]) if timed else None,
        },
        "efficiency": {
            "turns_per_task": _mean(_present(results, "n_turns")),
            "exec_runs_per_task": exec_runs / len(timed) if timed else None,
            "exec_error_rate": (sum(r.get("exec_errors") or 0 for r in timed) / exec_runs) if exec_runs else None,
            "tasks_with_exec_error": sum(1 for r in timed if r.get("exec_errors")),
            "no_code_turns_per_task": _mean(_present(timed, "no_code_turns")),
        },
        "output_diagnostics": {
            "tasks_with_target_scanned": len(with_target),
            "tasks_with_formula_in_target": sum(1 for r in with_target if r.get("target_formula_cells")),
            "tasks_with_uncached_formula_in_target": sum(1 for r in with_target
                                                         if r.get("target_uncached_formula_cells")),
            "tasks_with_diagnostics_skipped": sum(r.get("target_diagnostics_status") == "range_too_large"
                                                   for r in results),
            "tasks_with_diagnostics_error": sum(r.get("target_diagnostics_status") == "error" for r in results),
            "tasks_with_all_target_empty": sum(1 for r in with_target if r["target_empty_cells"] == r["target_cells"]),
            "tasks_with_target_unchanged": sum(1 for r in with_target if r["target_unchanged_cells"] == r["target_cells"]),
            "tasks_with_missing_target_sheet": sum(1 for r in with_target if r.get("target_missing_sheet")),
        },
        "time": {
            # Tasks run independently in parallel threads, so per-task wall time is end-to-end latency.
            "task_wall_time_mean_s": _mean(_present(timed, "wall_time_s")),
            "task_wall_time_p50_s": _percentile(_present(timed, "wall_time_s"), 0.5),
            "task_wall_time_p95_s": _percentile(_present(timed, "wall_time_s"), 0.95),
            "llm_latency_per_call_s": (sum(_present(timed, "llm_latency_s")) / llm_calls) if llm_calls else None,
            "jev_latency_per_call_s": (sum(_present(timed, "jev_latency_s")) / jev_calls) if jev_calls else None,
            "exec_time_per_run_s": (sum(_present(timed, "exec_time_s")) / exec_runs) if exec_runs else None,
            "batch_wall_time_s": batch_wall_time_s,
            "batch_wall_time_scope": "current_invocation",
            "workers": workers,
        },
        **({"react": react} if (react := _react_summary(timed)) else {}),
    }


def _react_summary(rows: list[dict]) -> dict | None:
    """Tool-loop breakdown for mode=react rows (absent for codegen runs)."""
    rows = [r for r in rows if r.get("react_llm_turns") is not None]
    if not rows:
        return None
    stops: dict[str, int] = {}
    for r in rows:
        stops[r.get("react_stop") or "unknown"] = stops.get(r.get("react_stop") or "unknown", 0) + 1
    return {
        "tasks": len(rows),
        "llm_turns_per_task": _mean(_present(rows, "react_llm_turns")),
        "tool_calls_per_task": _mean(_present(rows, "react_tool_calls")),
        "probe_calls_per_task": _mean(_present(rows, "react_probe_calls")),
        "probe_error_rate": (sum(_present(rows, "react_probe_errors")) / sum(_present(rows, "react_probe_calls"))
                             if sum(_present(rows, "react_probe_calls")) else None),
        "write_calls_per_task": _mean(_present(rows, "react_write_calls")),
        "solution_runs_per_task": _mean(_present(rows, "react_solution_runs")),
        "blocked_calls_per_task": _mean(_present(rows, "react_blocked_calls")),
        "controller_probes_per_task": _mean([r.get("react_controller_probes") or 0 for r in rows]),
        "gated_calls_per_task": _mean([r.get("react_gated_calls") or 0 for r in rows]),
        "stop_refusals_per_task": _mean([r.get("react_stop_refused") or 0 for r in rows]),
        "first_solution_turn_mean": _mean(_present(rows, "react_first_solution_turn")),
        "tasks_without_solution": sum(1 for r in rows if r.get("react_first_solution_turn") is None),
        "stop_reasons": dict(sorted(stops.items())),
    }


def write_summary(out_dir: str, results: list[dict], *, batch_wall_time_s: float, workers: int) -> None:
    if not results:
        return
    with open(os.path.join(out_dir, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summarize(results, batch_wall_time_s=batch_wall_time_s, workers=workers), f,
                  ensure_ascii=False, indent=2)
