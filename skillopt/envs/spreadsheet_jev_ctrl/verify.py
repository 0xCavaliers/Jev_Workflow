"""#8 Result Verification for SpreadsheetBench ReAct runs.

In the ReAct baseline the LLM runs ``solution.py``, reads the output (and the auto-verify note) and
decides by itself whether to stop or keep fixing. Here that decision is Jev's:

- After every ``solution.py`` run, Jev answers a Noul: does the saved output complete the task?
- "Yes": the loop ends right there, whatever the LLM would have done next.
- "No": the LLM keeps going; if it tries to stop, it is told the output is not accepted yet (with
  the answer-area evidence) and must fix and rerun. At most ``max_rejections`` such refusals per task.

Before the first run, and when Jev errors, the LLM decides as in the baseline.

``decider="llm"`` is the control: the same state and question go to the target LLM in a separate call
(answering true/false), and the rest of the flow is identical. Evidence comes from the
input and the saved output only (never the gold workbook), with the same counts and sample as the
codegen #8 gate.
"""
from __future__ import annotations

import json
import os
import re
import time

from skillopt.envs.spreadsheet_jev_ctrl.gate import collect_evidence
from skillopt.model.jev_client import get_answers

_CODE_CHARS = 6000
_RUN_CHARS = 2500
_FEEDBACK_SAMPLE = 10
_LLM_MAX_OUTPUT_TOKENS = 4000
DECIDERS = ("jev", "llm")

_QUESTION = (
    "A Python script (solution_script) was run to carry out the spreadsheet instruction; run_output "
    "is what it printed plus an automatic check of the saved file. output_evidence describes the "
    "answer range in the saved workbook as the checker will read it: computed cell values "
    "(formulas are not recalculated, so a formula without a computed value reads as empty), the "
    "matching input values, and counts. Is the task complete, so that the output can be submitted "
    "as it is? Answer no if the script failed, the answer range is empty or partly empty where "
    "values are expected, still holds unevaluated formulas, is unchanged although new values are "
    "asked for, or the script's logic or values do not match the instruction.")
_CRITERIA = {
    "true": "The saved output completes the instruction and can be submitted",
    "false": "The output is missing, incomplete or wrong and the script should be fixed",
}


def _llm_decide(state: dict, cost: dict) -> bool:
    """Same state and question as the Jev call, answered by the target LLM in a separate call."""
    from skillopt.envs.spreadsheetbench.metrics import add_llm
    from skillopt.model import chat_target_messages

    prompt = (f"{_QUESTION}\n\nAnswer true if: {_CRITERIA['true']}.\nAnswer false if: {_CRITERIA['false']}.\n\n"
              f"State:\n{json.dumps(state, ensure_ascii=False, default=str)}\n\n"
              'Reply with only a JSON object: {"output_complete": true} or {"output_complete": false}.')
    started, usage, failed = time.monotonic(), {}, True
    try:
        raw, usage = chat_target_messages(messages=[{"role": "user", "content": prompt}],
                                          max_completion_tokens=_LLM_MAX_OUTPUT_TOKENS, retries=5,
                                          stage="rollout")
        failed = False
    finally:
        add_llm(cost, usage, time.monotonic() - started, error=failed)
        cost["verify_llm_calls"] = cost.get("verify_llm_calls", 0) + 1
    match = re.search(r'"output_complete"\s*:\s*(true|false)', str(raw or ""), re.I)
    if not match:
        raise ValueError(f"unparsable LLM verify reply: {str(raw or '')[:80]!r}")
    return match.group(1).lower() == "true"


def _clip(text: str, limit: int) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + "\n...[truncated]...\n" + text[-half:]


def _evidence_text(evidence: dict) -> str:
    lines = [f"Answer range: {evidence.get('answer_position')}"]
    if evidence.get("target_cells") is not None:
        lines.append(f"- {evidence['target_cells']} target cells; {evidence['target_empty_cells']} are empty; "
                     f"{evidence['target_uncached_formula_cells']} hold a formula with no computed value (the checker "
                     f"reads computed values, so these read as empty); {evidence['target_unchanged_cells']} are "
                     "unchanged from the input.")
    for row in (evidence.get("sample") or [])[:_FEEDBACK_SAMPLE]:
        lines.append(f"  {row['cell']}: {row['output_value']!r}" + (" (formula)" if row["output_is_formula"] else ""))
    return "\n".join(lines)


class RunVerifier:
    """``post_run_gate`` for the ReAct loop; records every decision in the task's cost record."""

    def __init__(self, client, *, item: dict, input_path: str, output_path: str, work_dir: str,
                 answer_position: str, cost: dict | None, threshold: float = 0.5, max_rejections: int = 2,
                 decider: str = "jev"):
        if decider not in DECIDERS:
            raise ValueError(f"decider must be one of {DECIDERS}, got {decider!r}")
        self.client, self.item, self.decider = client, item, decider
        self.input_path, self.output_path, self.work_dir = input_path, output_path, work_dir
        self.answer_position = answer_position
        self.threshold, self.max_rejections = threshold, max_rejections
        self.cost = cost if cost is not None else {}
        self.cost.setdefault("verify_checks", [])
        self.accepted = None   # latest decision: True / False / None (no run yet or Jev error)
        self.evidence: dict = {}
        self.rejections = 0

    def after_run(self, run_output: str) -> bool:
        """Called after each solution.py run. Returns True when the decider accepts (the loop should end)."""
        started = time.monotonic()
        self.evidence = collect_evidence(self.input_path, self.output_path, self.answer_position)
        record: dict = {"run": len(self.cost["verify_checks"]) + 1,
                        "evidence": {k: v for k, v in self.evidence.items() if k != "sample"}}
        try:
            solution = os.path.join(self.work_dir, "solution.py")
            code = open(solution, encoding="utf-8").read() if os.path.exists(solution) else ""
            state = {
                "instruction": self.item.get("instruction", ""),
                "instruction_type": self.item.get("instruction_type", ""),
                "answer_position": self.answer_position,
                "solution_script": _clip(code, _CODE_CHARS),
                "run_output": _clip(run_output, _RUN_CHARS),
                "output_evidence": self.evidence,
            }
            if self.decider == "llm":
                self.accepted = _llm_decide(state, self.cost)
                record.update(accept=self.accepted, reason="llm")
                self.cost["verify_checks"].append(record)
                return self.accepted
            raw = self.client.decide(state=state, questions={"output_complete": {
                "type": "noul", "instructions": _QUESTION, "criteria": _CRITERIA}})
            p = float(get_answers(raw)["output_complete"]["noul"])
            usage = raw.get("usage") or {}
            self.cost["jev_input_tokens"] = self.cost.get("jev_input_tokens", 0) + int(usage.get("input_tokens") or 0)
            self.cost["jev_output_tokens"] = self.cost.get("jev_output_tokens", 0) + int(usage.get("output_tokens") or 0)
            self.accepted = p >= self.threshold
            record.update(probability=p, accept=self.accepted, reason="jev")
        except Exception as exc:  # noqa: BLE001 - no decision: the LLM decides as in the baseline
            self.accepted = None
            record.update(accept=None, reason=f"{self.decider}_error: {type(exc).__name__}: {exc}"[:200])
            if self.decider == "jev":
                self.cost["jev_call_errors"] = self.cost.get("jev_call_errors", 0) + 1
        finally:
            if self.decider == "jev":
                self.cost["jev_calls"] = self.cost.get("jev_calls", 0) + 1
                self.cost["jev_latency_s"] = self.cost.get("jev_latency_s", 0.0) + time.monotonic() - started
        self.cost["verify_checks"].append(record)
        return bool(self.accepted)

    def on_stop(self) -> str | None:
        """The LLM wants to stop. Returns feedback to keep it going, or None to let it stop."""
        if self.accepted is not False or self.rejections >= self.max_rejections:
            return None
        self.rejections += 1
        self.cost["verify_rejections"] = self.rejections
        return ("[controller] The saved output is not accepted yet, so the task is not finished. Re-read the "
                "instruction, fix solution.py with `write_file` and run it again.\n" + _evidence_text(self.evidence))
