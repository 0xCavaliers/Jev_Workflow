"""#8 Result Verification gate for SpreadsheetBench codegen runs.

The baseline accepts the first output whose script executes without error. This adds a gate at that
point: objective evidence is read from the produced workbook (never the gold workbook), a decision is
made to accept it or send it back for one revision, and on rejection the LLM gets the same evidence
as feedback.

Two deciders share the evidence and the feedback, so only the decision differs:
- ``code``: fixed rule, reject when the answer range is entirely empty or holds formulas with no
  cached value (the checker reads computed values, so those read as empty).
- ``llm``: the target LLM is shown the same evidence and the same question and answers yes/no
  (the self-check the baseline skill asks for but the codegen loop never runs).
- ``jev``: a Jev Noul answers the same question, replacing the LLM's decision.
"""
from __future__ import annotations

import json
import re
import time

import openpyxl

from skillopt.envs.spreadsheetbench.metrics import _MAX_TARGET_CELLS, _target_cells, target_stats
from skillopt.model.jev_client import get_answers

GATE_MODES = ("code", "llm", "jev")
_LLM_MAX_OUTPUT_TOKENS = 4000
_SAMPLE_CELLS = 40
_FEEDBACK_SAMPLE = 10
_VALUE_CHARS = 60


def _short(value) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if len(text) <= _VALUE_CHARS else text[:_VALUE_CHARS - 3] + "..."


def collect_evidence(input_path: str, output_path: str, answer_position: str) -> dict:
    """Counts plus a sample of the answer range: input value, output value, formula flag."""
    stats = target_stats(input_path, output_path, answer_position)
    evidence = {"answer_position": answer_position, **{k: v for k, v in stats.items() if k.startswith("target_")},
                "sample": []}
    if stats.get("target_diagnostics_status") != "complete":
        return evidence
    try:
        wb_in = openpyxl.load_workbook(input_path, data_only=False)
        wb_val = openpyxl.load_workbook(output_path, data_only=True)
        wb_raw = openpyxl.load_workbook(output_path, data_only=False)
    except Exception:  # noqa: BLE001 - the counts are still usable
        return evidence
    try:
        cells = _target_cells(answer_position, wb_in.sheetnames[0])[:min(_SAMPLE_CELLS, _MAX_TARGET_CELLS)]
        for sheet, name in cells:
            if sheet not in wb_val.sheetnames:
                continue
            raw = wb_raw[sheet][name]
            evidence["sample"].append({
                "cell": f"{sheet}!{name}",
                "input_value": _short(wb_in[sheet][name].value) if sheet in wb_in.sheetnames else None,
                "output_value": _short(wb_val[sheet][name].value),
                "output_is_formula": raw.data_type == "f",
            })
    finally:
        for wb in (wb_in, wb_val, wb_raw):
            wb.close()
    return evidence


def code_rule(evidence: dict) -> tuple[bool, str]:
    cells, empty = evidence.get("target_cells"), evidence.get("target_empty_cells")
    if evidence.get("target_uncached_formula_cells"):
        return False, "uncached_formula_in_target"
    if cells and empty == cells:
        return False, "target_all_empty"
    return True, "ok"


def feedback_text(evidence: dict) -> str:
    lines = [
        "A controller check of your saved output did not accept it.",
        f"Answer range: {evidence.get('answer_position')}",
    ]
    if evidence.get("target_cells") is not None:
        lines.append(
            f"- {evidence['target_cells']} target cells; {evidence['target_empty_cells']} are empty; "
            f"{evidence['target_uncached_formula_cells']} hold a formula with no computed value "
            f"(the checker reads computed values, so these read as empty); "
            f"{evidence['target_unchanged_cells']} are unchanged from the input."
        )
    sample = evidence.get("sample") or []
    if sample:
        lines.append("Sample of target cells in your output:")
        for row in sample[:_FEEDBACK_SAMPLE]:
            flag = " (formula)" if row["output_is_formula"] else ""
            lines.append(f"  {row['cell']}: {row['output_value']!r}{flag}")
    lines.append(
        "Re-read the instruction and the answer range, then return a complete corrected Python script "
        "inside a ```python``` block."
    )
    return "\n".join(lines)


_QUESTION = (
        "A script edited a spreadsheet to follow the instruction. output_evidence describes the "
        "requested answer range in the saved workbook as the checker will read it: computed cell "
        "values (formulas are not recalculated, so a formula without a computed value reads as "
        "empty), the matching input values, and counts. Is this output plausibly a complete and "
        "correct result for the instruction? Answer no if the range is empty or partly empty where "
        "values are expected, still holds unevaluated formulas, is unchanged although the instruction "
        "asks for new values, or shows values inconsistent with the instruction."
)
_CRITERIA = {
    "true": "The answer range holds a plausible complete result for the instruction",
    "false": "The answer range is empty, incomplete, unevaluated, unchanged or inconsistent",
}


def jev_decide(client, *, instruction: str, evidence: dict, threshold: float) -> dict:
    state = {"instruction": instruction, "output_evidence": evidence}
    raw = client.decide(state=state, questions={
        "output_acceptable": {
            "type": "noul",
            "instructions": _QUESTION,
            "criteria": _CRITERIA,
        },
    })
    probability = float(get_answers(raw)["output_acceptable"]["noul"])
    return {"probability": probability, "accept": probability >= threshold, "usage": raw.get("usage") or {}}


def llm_decide(*, instruction: str, evidence: dict, cost: dict) -> dict:
    """Same state and question as the Jev gate, answered by the target LLM in a separate call."""
    from skillopt.envs.spreadsheetbench import codegen_agent as agent

    state = {"instruction": instruction, "output_evidence": evidence}
    prompt = (
        f"{_QUESTION}\n\nAnswer true if: {_CRITERIA['true']}.\nAnswer false if: {_CRITERIA['false']}.\n\n"
        f"State:\n{json.dumps(state, ensure_ascii=False, default=str)}\n\n"
        'Reply with only a JSON object: {"output_acceptable": true} or {"output_acceptable": false}.'
    )
    client = agent.get_target_client() if agent.get_target_backend() == "openai_chat" else None
    raw = agent._target_call(client, agent._get_deployment(), [{"role": "user", "content": prompt}],
                             _LLM_MAX_OUTPUT_TOKENS, 120, cost)
    match = re.search(r'"output_acceptable"\s*:\s*(true|false)', raw or "", re.I)
    if not match:
        raise ValueError(f"unparsable LLM gate reply: {(raw or '')[:80]!r}")
    return {"accept": match.group(1).lower() == "true"}


class OutputGate:
    """Per-task gate passed to ``run_multi``; records every decision in the task's cost record."""

    def __init__(self, *, mode: str, item: dict, input_path: str, answer_position: str, cost: dict | None,
                 client=None, threshold: float = 0.5, max_revisions: int = 1):
        if mode not in GATE_MODES:
            raise ValueError(f"gate mode must be one of {GATE_MODES}, got {mode!r}")
        self.mode, self.item, self.input_path, self.answer_position = mode, item, input_path, answer_position
        self.client, self.threshold, self.max_revisions = client, threshold, max_revisions
        self.cost = cost if cost is not None else {}
        self.cost.setdefault("gate_checks", [])

    def __call__(self, output_path: str, code: str, revisions_used: int) -> tuple[bool, str]:
        evidence = collect_evidence(self.input_path, output_path, self.answer_position)
        record = {"revision": revisions_used, "mode": self.mode,
                  "evidence": {k: v for k, v in evidence.items() if k != "sample"}}
        if revisions_used >= self.max_revisions:
            record.update(accept=True, reason="revision_budget_used")
        elif self.mode == "code":
            accept, reason = code_rule(evidence)
            record.update(accept=accept, reason=reason)
        elif self.mode == "llm":
            try:
                decision = llm_decide(instruction=self.item.get("instruction", ""), evidence=evidence,
                                      cost=self.cost)
                record.update(accept=decision["accept"], reason="llm")
            except Exception as exc:  # noqa: BLE001 - accept, as in the baseline
                record.update(accept=True, reason=f"llm_error: {type(exc).__name__}: {exc}"[:200])
            self.cost["gate_llm_calls"] = self.cost.get("gate_llm_calls", 0) + 1
        else:
            started = time.monotonic()
            try:
                decision = jev_decide(self.client, instruction=self.item.get("instruction", ""),
                                      evidence=evidence, threshold=self.threshold)
                record.update(accept=decision["accept"], probability=decision["probability"], reason="jev")
                self.cost["jev_input_tokens"] = self.cost.get("jev_input_tokens", 0) + int(decision["usage"].get("input_tokens") or 0)
                self.cost["jev_output_tokens"] = self.cost.get("jev_output_tokens", 0) + int(decision["usage"].get("output_tokens") or 0)
            except Exception as exc:  # noqa: BLE001 - accept, as in the baseline
                record.update(accept=True, reason=f"jev_error: {type(exc).__name__}: {exc}"[:200])
                self.cost["jev_call_errors"] = self.cost.get("jev_call_errors", 0) + 1
            self.cost["jev_calls"] = self.cost.get("jev_calls", 0) + 1
            self.cost["jev_latency_s"] = self.cost.get("jev_latency_s", 0.0) + time.monotonic() - started
        self.cost["gate_checks"].append(record)
        return record["accept"], feedback_text(evidence)
