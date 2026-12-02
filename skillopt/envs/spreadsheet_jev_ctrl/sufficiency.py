"""#7 Information Sufficiency for SpreadsheetBench ReAct runs.

In the ReAct baseline the LLM decides, turn by turn, whether to keep inspecting the workbook or to
start writing ``solution.py``. Here that decision is Jev's, up to the first ``solution.py`` write:

- At the start and after every inspection the LLM runs, Jev answers a Noul: is the information
  gathered so far enough to write a correct script?
- If Jev says no and the LLM tries to write ``solution.py`` (or a command that saves a file), the
  write is not executed and the LLM is told to inspect more.
- If Jev says yes and the LLM tries to inspect again, the inspection is not executed and the LLM is
  told to write ``solution.py`` now.

What to inspect stays the LLM's choice (its commands run as in the baseline). After the first
``solution.py`` write the gate is off, so revising and stopping are unchanged. Safety limits: after
``max_probes`` inspections the gate counts as "enough"; after ``max_rejections`` refused actions in
the task, further actions go through (recorded as forced). The limit is per task, not in a row: a
refused write followed by an allowed inspection would otherwise reset it, and the LLM was refused
until it gave up without writing anything.
"""
from __future__ import annotations

import re
import time

from skillopt.model.jev_client import get_answers

_CMD_CHARS = 600
_OBS_CHARS = 2500
# A bash command that saves a workbook or writes a file is acting on the task, not inspecting.
_WRITES = re.compile(r"\.save\(|to_excel\(|open\([^)]*['\"][wa]b?['\"]|\.write_text\(|\.write_bytes\(")

INSPECT_MORE = ("[controller] Not executed: the information gathered so far is not yet enough to write a "
                "correct solution. Inspect the workbook further first (use `bash` with a Python command).")
WRITE_NOW = ("[controller] Not executed: the information gathered so far is enough. Write `solution.py` "
             "with `write_file` now, then run it.")


def _clip(text: str, limit: int) -> str:
    text = text or ""
    return text if len(text) <= limit else text[:limit - 30] + f"...[truncated, {len(text)} chars]"


class SufficiencyGate:
    """``pre_write_gate`` for the ReAct loop; records every decision in the task's cost record."""

    def __init__(self, client, *, item: dict, answer_position: str, cost: dict | None,
                 threshold: float = 0.5, max_probes: int = 6, max_rejections: int = 2):
        self.client, self.item, self.answer_position = client, item, answer_position
        self.threshold, self.max_probes, self.max_rejections = threshold, max_probes, max_rejections
        self.cost = cost if cost is not None else {}
        self.cost.setdefault("sufficiency_checks", [])
        self.cost.setdefault("sufficiency_rejections", [])
        self.inspections: list[dict] = []
        self.done = False          # first solution.py write went through
        self.sufficient = None     # latest decision
        self.rejections = 0

    @staticmethod
    def is_write_command(cmd: str) -> bool:
        return bool(_WRITES.search(cmd or ""))

    def _decide(self) -> None:
        if len(self.inspections) >= self.max_probes:
            self.sufficient = True
            self.cost["sufficiency_checks"].append({"n_inspections": len(self.inspections), "sufficient": True,
                                                    "reason": "max_probes"})
            return
        started = time.monotonic()
        record: dict = {"n_inspections": len(self.inspections)}
        try:
            raw = self.client.decide(state={
                "instruction": self.item.get("instruction", ""),
                "instruction_type": self.item.get("instruction_type", ""),
                "answer_position": self.answer_position,
                "inspections_so_far": self.inspections,
            }, questions={"information_sufficient": {
                "type": "noul",
                "instructions": (
                    "A Python script will read the workbook, carry out the instruction and write the result into "
                    "answer_position. inspections_so_far lists the commands already run on the workbook and their "
                    "output. Is this information enough to write a correct script now: the relevant sheets, header "
                    "rows, columns and their value formats, where the data ends, and how the answer area relates to "
                    "the source data are known, so no further inspection is needed?"),
                "criteria": {
                    "true": "Enough is known about the workbook to write a correct script now",
                    "false": "Something the script depends on is still unknown and should be inspected first",
                },
            }})
            p = float(get_answers(raw)["information_sufficient"]["noul"])
            usage = raw.get("usage") or {}
            self.cost["jev_input_tokens"] = self.cost.get("jev_input_tokens", 0) + int(usage.get("input_tokens") or 0)
            self.cost["jev_output_tokens"] = self.cost.get("jev_output_tokens", 0) + int(usage.get("output_tokens") or 0)
            self.sufficient = p >= self.threshold
            record.update(probability=p, sufficient=self.sufficient, reason="jev")
        except Exception as exc:  # noqa: BLE001 - no decision: the LLM's action goes through as in the baseline
            self.sufficient = None
            record.update(sufficient=None, reason=f"jev_error: {type(exc).__name__}: {exc}"[:200])
            self.cost["jev_call_errors"] = self.cost.get("jev_call_errors", 0) + 1
        finally:
            self.cost["jev_calls"] = self.cost.get("jev_calls", 0) + 1
            self.cost["jev_latency_s"] = self.cost.get("jev_latency_s", 0.0) + time.monotonic() - started
        self.cost["sufficiency_checks"].append(record)

    def allow(self, action: str) -> tuple[bool, str]:
        """``action`` is "probe" or "write". Returns (execute?, message if not executed)."""
        if self.done:
            return True, ""
        if self.sufficient is None and not self.cost["sufficiency_checks"]:
            self._decide()  # first decision, before any inspection
        if self.sufficient is None or (action == "write") == self.sufficient:
            return True, ""
        if self.rejections >= self.max_rejections:  # cap reached: Jev's decision is overridden
            self.cost["sufficiency_rejections"].append({"action": action, "forced": True,
                                                        "n_inspections": len(self.inspections)})
            return True, ""
        self.rejections += 1
        self.cost["sufficiency_rejections"].append({"action": action, "n_inspections": len(self.inspections)})
        return False, (INSPECT_MORE if action == "write" else WRITE_NOW)

    def observe(self, cmd: str, output: str) -> None:
        """An inspection ran before the first write: record it and decide again."""
        if self.done:
            return
        self.inspections.append({"command": _clip(cmd, _CMD_CHARS), "output": _clip(output, _OBS_CHARS)})
        self._decide()

    def wrote_solution(self) -> None:
        self.done = True
