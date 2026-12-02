"""#3 Task Requirement Interpretation for SpreadsheetBench codegen runs.

In the baseline the LLM reads the instruction and decides, while writing the script, what kind of
operation the task is and which skill rules apply. Here Jev makes that choice before codegen: from
the same inputs the LLM gets (instruction, instruction type, answer position, workbook preview) it
picks one task category. The LLM prompt then names the category and lists the skill rules grouped
under it. The full skill stays in the system prompt and the rest of the loop is the baseline.
"""
from __future__ import annotations

import time

from skillopt.model.jev_client import get_answers

# Category -> (description given to Jev and the LLM, prefixes of the skill rules grouped under it).
CATEGORIES: dict[str, tuple[str, tuple[str, ...]]] = {
    "row_fill": (
        "Compute or fill a value for each row/cell of a target column or range from other cells in the "
        "same row (arithmetic, conditions, IF-style logic, copying every nth value, balancing values)",
        ("Create small helper functions", "Preserve intended blanks", "For blank-sensitive logic",
         "Prefer simple, auditable", "Use existing formulas in the workbook", "For blank-sensitive formula",
         "For “every nth row”", "When a target range includes special rows", "For residual-balancing",
         "For time-threshold rows"),
    ),
    "lookup": (
        "Look up or match values from another table, sheet or grid by one or more keys "
        "(VLOOKUP / INDEX-MATCH / XLOOKUP style, category or interval tables, schedules from a template)",
        ("Choose the comparison operator", "Create small helper functions", "For joins, deduplication",
         "For outputs that depend on other rows", "For lookups, filters, joins", "For numeric aggregation",
         "For lookup/category tasks", "For INDEX/MATCH problems", "For schedule/calendar fill"),
    ),
    "aggregate": (
        "Summarize records into totals, counts, averages or a summary grid by group, criteria or period "
        "(SUMIFS / COUNTIFS / crosstab / monthly summary)",
        ("Create small helper functions", "Normalize date keys", "For monthly or period summary",
         "For date ranges and rolling", "For joins, deduplication", "For outputs that depend on other rows",
         "For filtered lists, summaries", "For numeric aggregation", "When a target range includes special rows"),
    ),
    "filter_list": (
        "Produce a list of matching records: filter, extract, deduplicate or list unique values into a "
        "target area",
        ("Choose the comparison operator", "For joins, deduplication", "For lookups, filters, joins",
         "When replacing a generated output area", "For filtered lists, summaries", "Preserve intended blanks",
         "For numeric aggregation"),
    ),
    "restructure": (
        "Change the sheet structure: delete, insert, move, sort, split or merge rows/columns/sheets, or "
        "carry out a multi-step macro-like procedure",
        ("When replacing a generated output area", "When the instruction names a destination range",
         "For filtered lists, summaries", "For multi-step macro/VBA-style"),
    ),
    "text_datetime": (
        "Transform text, numbers, dates or times inside cells: parse, extract, split, join, convert or "
        "reformat values",
        ("Create small helper functions", "Normalize date keys", "For date ranges and rolling",
         "For time extraction or time-threshold", "For lookups, filters, joins"),
    ),
    "formatting": (
        "Change cell formatting: fills, fonts, borders, alignment, number formats, highlighting",
        ("If the instruction includes formatting changes", "When replacing a generated output area"),
    ),
}


def skill_rules(skill_text: str) -> dict[str, list[str]]:
    """Rule paragraphs of the skill, grouped by category (matched by their opening words)."""
    paragraphs = [p.strip() for p in skill_text.split("\n") if p.strip()]
    out = {}
    for key, (_, prefixes) in CATEGORIES.items():
        rules = []
        for prefix in prefixes:
            hit = next((p for p in paragraphs if p.lstrip("- ").startswith(prefix)), None)
            if hit is None:
                raise ValueError(f"skill rule not found for {key}: {prefix!r}")
            rules.append(hit.lstrip("- "))
        out[key] = rules
    return out


def guidance_text(category: str, rules: dict[str, list[str]]) -> str:
    lines = ["# Task category", f"{category}: {CATEGORIES[category][0]}.",
             "Skill rules that apply to this category:"]
    lines += [f"- {r}" for r in rules[category]]
    return "\n".join(lines)


def jev_choose(client, *, instruction: str, instruction_type: str, answer_position: str, preview: str) -> dict:
    raw = client.decide(
        state={"instruction": instruction, "instruction_type": instruction_type,
               "answer_position": answer_position, "workbook_preview": preview},
        questions={"task_category": {
            "type": "choice",
            "instructions": ("A spreadsheet task will be solved by a Python script that edits the workbook and "
                             "writes the answer into answer_position. Select the kind of operation the "
                             "instruction asks for."),
            "criteria": {k: v[0] for k, v in CATEGORIES.items()},
        }},
    )
    answer = get_answers(raw)["task_category"]
    choice = answer.get("choice")
    if choice not in CATEGORIES:
        raise ValueError(f"invalid task_category choice: {choice!r}")
    return {"category": choice, "probabilities": answer.get("probabilities"), "usage": raw.get("usage") or {}}


class TaskInterpreter:
    """``task_guidance_factory``: one Jev choice per task; records the decision and Jev cost."""

    def __init__(self, client, skill_text: str):
        self.client, self.rules = client, skill_rules(skill_text)

    def __call__(self, item: dict, input_path: str, answer_position: str, cost: dict | None) -> str:
        from skillopt.envs.spreadsheetbench.codegen_agent import _preview_workbook

        cost = cost if cost is not None else {}
        started = time.monotonic()
        record: dict = {}
        try:
            decision = jev_choose(self.client, instruction=item.get("instruction", ""),
                                  instruction_type=item.get("instruction_type", ""),
                                  answer_position=answer_position, preview=_preview_workbook(input_path))
            record = {"category": decision["category"], "probabilities": decision["probabilities"]}
            cost["jev_input_tokens"] = cost.get("jev_input_tokens", 0) + int(decision["usage"].get("input_tokens") or 0)
            cost["jev_output_tokens"] = cost.get("jev_output_tokens", 0) + int(decision["usage"].get("output_tokens") or 0)
            guidance = guidance_text(decision["category"], self.rules)
        except Exception as exc:  # noqa: BLE001 - fall back to the baseline prompt
            record = {"category": None, "error": f"{type(exc).__name__}: {exc}"[:200]}
            cost["jev_call_errors"] = cost.get("jev_call_errors", 0) + 1
            guidance = ""
        cost["jev_calls"] = cost.get("jev_calls", 0) + 1
        cost["jev_latency_s"] = cost.get("jev_latency_s", 0.0) + time.monotonic() - started
        cost["interpretation"] = record
        return guidance
