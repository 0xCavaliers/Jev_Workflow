from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from skillopt.envs.officeqa import metrics
from skillopt.envs.officeqa import rollout as base_rollout
from skillopt.envs.officeqa_jev_ctrl import rollout as jev_rollout

SKILL = Path(__file__).resolve().parents[1] / "ckpt" / "officeqa_jev_ctrl" / "gpt5.5_skill_ctrl.md"
USAGE = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}
ITEM = {"id": "UID1", "question": "Total national defense expenditures in calendar 1940?",
        "ground_truth": "2,602", "source_files": [], "source_docs": []}
LEDGER = """<evidence_state>{"requirements":[{"id":"R1","measure":"national defense expenditures",
"period":"calendar 1940","period_basis":"calendar","unit":"millions"}],
"observations":[{"requirement_id":"R1","value":"2,602","unit":"millions","period":"1940",
"table_title":"Expenditures","row_label":"National defense","column_header":"Calendar year 1940",
"source":"f.txt:120","quote":"National defense ... 2,602"}],"open_issues":[],"formula":"read value"}</evidence_state>"""
ANSWER = """<computation>{"formula":"R1","operand_values":{"R1":"2602"},"conversions":"none",
"steps":"none","unrounded_result":"2602","final_answer":"2602"}</computation><answer>2602</answer>"""


def tool_call(i, name="grep"):
    return SimpleNamespace(
        id=f"c{i}", function=SimpleNamespace(name=name, arguments='{"pattern": "x", "path": "/f.txt"}'),
        model_dump=lambda mode="json": {"id": f"c{i}"})


def message(content="", tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls)


class HelperTests(unittest.TestCase):
    def test_tool_stats(self):
        stats = metrics.tool_stats([("grep(a)", True), ("grep(a)", True), ("read(b)", False)])
        self.assertEqual(stats, {"tool_calls": 3, "empty_tool_results": 2, "repeated_tool_calls": 1})

    def test_empty_observation(self):
        self.assertTrue(metrics.is_empty_observation("[no matches]"))
        self.assertTrue(metrics.is_empty_observation("[read error: path not allowed]"))
        self.assertFalse(metrics.is_empty_observation("120: National defense 2,602"))

    def test_summary_skips_rows_without_cost(self):
        rows = [{"hard": 1, "soft": 1.0, "predicted_answer": "1", "llm_calls": 2, "llm_prompt_tokens": 10,
                 "llm_completion_tokens": 2, "llm_total_tokens": 12, "llm_latency_s": 1.0, "jev_calls": 1,
                 "jev_input_tokens": 50, "jev_output_tokens": 5, "jev_latency_s": 0.5, "jev_call_errors": 0,
                 "wall_time_s": 3.0, "tool_calls": 4, "empty_tool_results": 1, "repeated_tool_calls": 0},
                {"hard": 0, "soft": 0.0, "predicted_answer": "", "fail_reason": "error: x"}]
        s = metrics.summarize(rows, batch_wall_time_s=5.0, workers=2)
        self.assertEqual((s["n_items"], s["n_items_with_cost"], s["quality"]["correct"]), (2, 1, 1))
        self.assertEqual(s["cost_per_item"]["llm_total_tokens"], 12)
        self.assertEqual(s["efficiency"]["empty_tool_result_rate"], 0.25)
        self.assertEqual((s["stability"]["runtime_error_items"], s["stability"]["no_answer_items"]), (1, 1))
        self.assertEqual(s["time"]["llm_latency_per_call_s"], 0.5)
        json.dumps(s)


class BaselineRolloutTests(unittest.TestCase):
    def test_offline_loop_records_cost_and_tools(self):
        replies = [(message("", [tool_call(0), tool_call(1)]), USAGE), (message("<answer>2602</answer>"), USAGE)]
        with tempfile.TemporaryDirectory() as out, \
                patch.object(base_rollout, "chat_target_messages", side_effect=lambda **_: replies.pop(0)), \
                patch.object(base_rollout, "is_target_exec_backend", return_value=False), \
                patch.object(base_rollout, "resolve_docs_roots", return_value=[]), \
                patch.object(base_rollout, "build_oracle_parsed_pages_context", return_value=""), \
                patch.object(base_rollout, "run_tool", return_value=("grep('x')", "[no matches]")):
            row = base_rollout.process_one(ITEM, out, "skill", max_tool_turns=5)
        self.assertEqual(row["hard"], 1)
        self.assertEqual((row["llm_calls"], row["llm_prompt_tokens"], row["llm_total_tokens"]), (2, 200, 220))
        self.assertEqual((row["tool_calls"], row["empty_tool_results"], row["repeated_tool_calls"]), (2, 2, 1))
        self.assertEqual((row["jev_calls"], row["jev_input_tokens"]), (0, 0))
        self.assertGreaterEqual(row["wall_time_s"], 0)


class FakeJev:
    def __init__(self, replies, fail=False):
        self.replies, self.fail = list(replies), fail

    def decide(self, *, state, questions):
        if self.fail:
            raise RuntimeError("down")
        return {"answers": self.replies.pop(0), "usage": {"input_tokens": 300, "output_tokens": 20}}


class JevRolloutTests(unittest.TestCase):
    def run_item(self, llm, jev, **kwargs):
        with tempfile.TemporaryDirectory() as out, \
                patch.object(jev_rollout, "JevClient", return_value=jev), \
                patch.object(jev_rollout, "chat_target_messages", side_effect=lambda **_: llm.pop(0)), \
                patch.object(jev_rollout, "resolve_docs_roots", return_value=[]), \
                patch.object(jev_rollout, "build_oracle_parsed_pages_context", return_value=""), \
                patch.object(jev_rollout, "run_tool", return_value=("read('f')", "120: National defense 2,602")):
            return jev_rollout.process_one(ITEM, out, SKILL.read_text(encoding="utf-8"), **kwargs)

    def test_llm_and_jev_cost_recorded(self):
        llm = [(message("", [tool_call(0, "read")]), USAGE), (message(LEDGER), USAGE), (message(ANSWER), USAGE)]
        jev = FakeJev([{"evidence_aligned": {"noul": 0.9}},
                       {"computation_conforms": {"noul": 0.9}, "format_conforms": {"noul": 0.9}}])
        row = self.run_item(llm, jev, jev_points=[7, 8])
        self.assertEqual(row["hard"], 1)
        self.assertEqual((row["llm_calls"], row["llm_total_tokens"]), (3, 330))
        self.assertEqual((row["jev_calls"], row["jev_input_tokens"], row["jev_output_tokens"]), (2, 600, 40))
        self.assertEqual((row["jev_call_errors"], row["tool_calls"], row["empty_tool_results"]), (0, 1, 0))

    def test_failed_jev_calls_are_counted(self):
        llm = [(message("<task_features>{}</task_features>"), USAGE), (message(LEDGER), USAGE), (message(ANSWER), USAGE)]
        row = self.run_item(llm, FakeJev([], fail=True), jev_points=[3, 7, 8])
        self.assertEqual(row["hard"], 1)
        self.assertEqual((row["jev_calls"], row["jev_call_errors"], row["jev_input_tokens"]), (3, 3, 0))
        self.assertEqual(row["llm_calls"], 3)


if __name__ == "__main__":
    unittest.main()
