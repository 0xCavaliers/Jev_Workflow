from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from skillopt.envs.officeqa_jev_ctrl import controller, rollout


SKILL_PATH = Path(__file__).resolve().parents[1] / "ckpt" / "officeqa_jev_ctrl" / "gpt5.5_skill_ctrl.md"


class FakeJev:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def decide(self, *, state, questions):
        self.calls.append({"state": state, "questions": questions})
        return {"answers": self.replies.pop(0)}


def interpretation_reply(task_type="time_series_aggregate", answer_format="single_number", **mods):
    reply = {
        "task_type": {"type": "choice", "choice": task_type, "probabilities": {task_type: 0.9}},
        "answer_format": {"type": "choice", "choice": answer_format},
    }
    for name in controller.MODIFIERS:
        reply[f"modifier_{name}"] = {"type": "noul", "noul": mods.get(name, 0.1)}
    return reply


LEDGER = """<evidence_state>{"requirements":[{"id":"R1","measure":"national defense expenditures",
"period":"calendar 1940","period_basis":"calendar","unit":"millions"}],
"observations":[{"requirement_id":"R1","value":"2,602","unit":"millions","period":"1940",
"table_title":"Expenditures","row_label":"National defense","column_header":"Calendar year 1940",
"source":"treasury_bulletin_1941_01.txt:120","quote":"National defense ... 2,602"}],
"open_issues":[],"formula":"read value","sufficient":true}</evidence_state>"""

ANSWER = """<computation>{"formula":"R1","operand_values":{"R1":"2602"},"conversions":"none",
"steps":"none","unrounded_result":"2602","final_answer":"2602"}</computation><answer>2602</answer>"""


def message(content="", tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls)


class SkillCompositionTests(unittest.TestCase):
    def test_checkpoint_skill_has_every_controller_module(self):
        _, modules = rollout.split_skill(SKILL_PATH.read_text(encoding="utf-8"))
        expected = (
            {f"task.{k}" for k in controller.TASK_TYPES}
            | {f"mod.{k}" for k in controller.MODIFIERS}
            | {f"format.{k}" for k in controller.ANSWER_FORMATS}
            | {f"acq.{k}" for k in controller.ACQUISITION_STRATEGIES}
            | {f"recover.{k}" for k in controller.RECOVERY_ACTIONS}
        )
        self.assertEqual(set(modules), expected)

    def test_compose_injects_only_selected_modules_and_keeps_slow_update(self):
        skill = SKILL_PATH.read_text(encoding="utf-8")
        text = rollout.compose_runtime_skill(skill, ["task.statistical_transform", "format.single_number"])
        self.assertIn("population standard deviation", text)
        self.assertNotIn("new cash", text)
        self.assertIn("<!-- SLOW_UPDATE_START -->", text)
        full = rollout.compose_runtime_skill(skill, None)
        self.assertIn("new cash", full)
        self.assertNotIn("recover.rephrase_search", full)
        self.assertNotIn("acq.fetch_missing_periods", full)


class ControllerTests(unittest.TestCase):
    def test_interpret_task_selects_modules(self):
        jev = FakeJev([interpretation_reply("statistical_transform", currency_or_scale_conversion=0.8)])
        result = controller.interpret_task(jev, "q", {"requested_measures": []})
        self.assertEqual(
            controller.selected_module_names(result),
            ["task.statistical_transform", "mod.currency_or_scale_conversion", "format.single_number"],
        )

    def test_interpret_task_rejects_unknown_choice(self):
        with self.assertRaises(ValueError):
            controller.interpret_task(FakeJev([interpretation_reply("guess")]), "q", {})

    def test_ledger_drops_model_sufficiency_verdict(self):
        ledger = controller.parse_ledger(LEDGER)
        self.assertNotIn("sufficient", ledger)
        self.assertEqual(controller.ledger_coverage(ledger)["score"], 1.0)

    def test_uncovered_requirement_rejected_without_jev_call(self):
        ledger = controller.parse_ledger(LEDGER)
        ledger["requirements"].append({"id": "R2", "measure": "x"})
        jev = FakeJev([])
        decision = controller.judge_sufficiency(jev, question="q", interpretation=None, ledger=ledger,
                                                source_evidence=[], threshold=0.7)
        self.assertFalse(decision["sufficient"])
        self.assertEqual(decision["coverage"]["missing_requirement_ids"], ["R2"])
        self.assertEqual(jev.calls, [])

    def test_verification_requires_both_checks(self):
        jev = FakeJev([{"computation_conforms": {"noul": 0.9}, "format_conforms": {"noul": 0.2}}])
        verdict = controller.verify_result(jev, question="q", interpretation=None, ledger=None,
                                           computation={}, final_answer="1", threshold=0.6)
        self.assertTrue(verdict["computation_ok"])
        self.assertFalse(verdict["accepted"])
        self.assertIn("unit, precision or template", controller.verification_feedback(verdict))


class RecoveryAndEvidenceTests(unittest.TestCase):
    def test_detect_failure_on_empty_streak_and_repeats(self):
        empty = [{"cmd": f"grep({i})", "empty": True} for i in range(3)]
        self.assertEqual(controller.detect_failure(empty, since=0), "3_consecutive_empty_tool_results")
        self.assertIsNone(controller.detect_failure(empty, since=3))
        repeats = [{"cmd": "read(a)", "empty": False}] * 3
        self.assertEqual(controller.detect_failure(repeats, since=0), "2_repeated_tool_calls")

    def test_cap_source_evidence_bounds_payload_and_prefers_cited(self):
        evidence = [{"source": "oracle pages", "text": "o" * 20000}]
        evidence += [{"source": f"read({i})", "text": "x" * 5000} for i in range(10)]
        evidence.insert(2, {"source": "read(hit)", "text": "National defense 2,602"})
        ledger = {"observations": [{"value": "2,602"}]}
        capped = controller.cap_source_evidence(evidence, ledger)
        self.assertLessEqual(sum(len(e["text"]) for e in capped), 30000)
        self.assertEqual(capped[1]["source"], "read(hit)")


class CodeRecheckTests(unittest.TestCase):
    def check(self, question, formula, operands, answer):
        return controller.recheck_computation(
            question, {"formula": formula, "operand_values": operands}, answer)

    def test_parse_number_formats(self):
        self.assertEqual(controller.parse_number("2,602"), 2602)
        self.assertEqual(controller.parse_number("$1.5 million"), 1.5)
        self.assertEqual(controller.parse_number("(45)"), -45)
        self.assertEqual(controller.parse_number("12.3%"), 12.3)

    def test_consistent_answer_ok(self):
        result = self.check("Percent change, rounded to two decimal places?",
                            "(R2 - R1) / R1 * 100", {"R1": "1,000", "R2": "1,234.5"}, "23.45")
        self.assertEqual(result["status"], "ok")

    def test_arithmetic_mismatch_flagged(self):
        result = self.check("What is the difference?", "abs(R1 - R2)", {"R1": "0.649", "R2": "521.91"}, "519.64")
        self.assertEqual(result["status"], "mismatch")
        self.assertIn("521.26", controller.recheck_feedback(result))

    def test_requested_precision_enforced(self):
        result = self.check("Round to the nearest thousandth.", "R1 / R2", {"R1": "1", "R2": "3"}, "0.33")
        self.assertEqual(result["status"], "mismatch")
        self.assertEqual(result["expected_rounded"], "0.333")

    def test_half_up_rounding_and_abs_bars(self):
        self.assertEqual(self.check("q", "|R1 - R2|", {"R1": "100", "R2": "9.185"}, "90.82")["status"], "ok")

    def test_statistics_functions(self):
        ops = {"R1": "2", "R2": "4", "R3": "4", "R4": "4", "R5": "5", "R6": "5", "R7": "7", "R8": "9"}
        ids = "[R1, R2, R3, R4, R5, R6, R7, R8]"
        self.assertEqual(self.check("q", f"pstdev({ids})", ops, "2")["status"], "ok")
        self.assertEqual(self.check("q to 3 decimal places", f"stdev({ids})", ops, "2.138")["status"], "ok")
        self.assertEqual(self.check("q", "ln(R2 / R1) * 100", ops, "69")["status"], "ok")

    def test_prose_or_unsafe_formula_skipped(self):
        self.assertEqual(self.check("q", "geometric mean of 80 values", {"R1": "1"}, "1")["status"], "skipped")
        self.assertEqual(self.check("q", "__import__('os')", {"R1": "1"}, "1")["status"], "skipped")
        self.assertEqual(self.check("q", "R1", {"R1": "1"}, "March")["status"], "skipped")


class RolloutTests(unittest.TestCase):
    def run_item(self, llm_replies, jev_replies, **kwargs):
        jev = FakeJev(jev_replies)
        llm = list(llm_replies)
        item = {"id": "UID1", "question": "Total national defense expenditures in calendar 1940?",
                "ground_truth": "2,602", "source_files": [], "source_docs": []}
        with tempfile.TemporaryDirectory() as out, \
                patch.object(rollout, "JevClient", return_value=jev), \
                patch.object(rollout, "chat_target_messages", side_effect=lambda **_: (llm.pop(0), {})), \
                patch.object(rollout, "resolve_docs_roots", return_value=[]), \
                patch.object(rollout, "build_oracle_parsed_pages_context", return_value=""):
            row = rollout.process_one(item, out, SKILL_PATH.read_text(encoding="utf-8"), **kwargs)
        return row, jev

    def test_full_pipeline_rejects_then_approves(self):
        features = message('<task_features>{"requested_measures":["national defense"]}</task_features>')
        partial = LEDGER.replace('"open_issues":[]', '"open_issues":[]').replace(
            '"requirements":[{', '"requirements":[{"id":"R0","measure":"m"},{')
        row, jev = self.run_item(
            [features, message(partial), message(LEDGER), message(ANSWER)],
            [interpretation_reply(), {"evidence_aligned": {"noul": 0.9}},
             {"computation_conforms": {"noul": 0.9}, "format_conforms": {"noul": 0.9}}],
            jev_points=[3, 7, 8],
        )
        self.assertEqual(row["hard"], 1)
        self.assertEqual(row["jev_task_type"], "time_series_aggregate")
        self.assertEqual(row["sufficiency_checks"], 2)
        self.assertTrue(row["evidence_approved"])
        self.assertTrue(row["verification_accepted"])
        self.assertIn("calendar-year total", row["target_system_prompt"])
        self.assertNotIn("new cash", row["target_system_prompt"])
        self.assertEqual(len(jev.calls), 3)

    def test_jev_failure_falls_back_and_still_answers(self):
        class Broken:
            def decide(self, **_):
                raise RuntimeError("down")
        llm = [message("<task_features>{}</task_features>"), message(LEDGER), message(ANSWER)]
        item = {"id": "UID2", "question": "q", "ground_truth": "2602", "source_files": [], "source_docs": []}
        with tempfile.TemporaryDirectory() as out, \
                patch.object(rollout, "JevClient", return_value=Broken()), \
                patch.object(rollout, "chat_target_messages", side_effect=lambda **_: (llm.pop(0), {})), \
                patch.object(rollout, "resolve_docs_roots", return_value=[]), \
                patch.object(rollout, "build_oracle_parsed_pages_context", return_value=""):
            row = rollout.process_one(item, out, SKILL_PATH.read_text(encoding="utf-8"))
            self.assertTrue(os.path.exists(os.path.join(out, "predictions", "UID2", "jev_trace.json")))
        self.assertEqual(row["hard"], 1)
        self.assertEqual(row["jev_errors"], 3)
        self.assertIn("interpretation_failed_all_modules", row["fallbacks"])

    def test_rejection_gets_acquisition_directive(self):
        row, jev = self.run_item(
            [message(LEDGER), message(LEDGER), message(ANSWER)],
            [{"evidence_aligned": {"noul": 0.2}},
             {"next_information": {"choice": "verify_table_context"}},
             {"evidence_aligned": {"noul": 0.9}}],
            jev_points=[6, 7],
        )
        self.assertEqual(row["acquisitions"], ["verify_table_context"])
        self.assertTrue(row["evidence_approved"])
        self.assertEqual(row["hard"], 1)

    def test_empty_streak_triggers_recovery_guidance(self):
        call = lambda i: SimpleNamespace(
            id=f"c{i}", function=SimpleNamespace(name="grep", arguments=f'{{"pattern":"p{i}","path":"/x"}}'),
            model_dump=lambda mode="json": {"id": f"c{i}"})
        llm = [message(tool_calls=[call(0), call(1), call(2)]), message(LEDGER), message(ANSWER)]
        jev = FakeJev([{"recovery_action": {"choice": "rephrase_search"}},
                       {"evidence_aligned": {"noul": 0.9}}])
        item = {"id": "UID3", "question": "q", "ground_truth": "2602", "source_files": [], "source_docs": []}
        with tempfile.TemporaryDirectory() as out, \
                patch.object(rollout, "JevClient", return_value=jev), \
                patch.object(rollout, "chat_target_messages", side_effect=lambda **kw: (llm.pop(0), {})), \
                patch.object(rollout, "resolve_docs_roots", return_value=[]), \
                patch.object(rollout, "build_oracle_parsed_pages_context", return_value=""), \
                patch.object(rollout, "run_tool", return_value=("grep(...)", "[no matches]")):
            row = rollout.process_one(item, out, SKILL_PATH.read_text(encoding="utf-8"), jev_points=[7, 9])
            conversation = (Path(out) / "predictions" / "UID3" / "conversation.json").read_text(encoding="utf-8")
        self.assertEqual(row["recoveries"], ["3_consecutive_empty_tool_results->rephrase_search"])
        self.assertIn("grep matches literal substrings only", conversation)
        self.assertEqual(row["hard"], 1)

    def test_termination_finalize_stops_retrieval(self):
        row, jev = self.run_item(
            [message(LEDGER), message(LEDGER), message(ANSWER)],
            [{"evidence_aligned": {"noul": 0.2}}, {"evidence_aligned": {"noul": 0.3}},
             {"termination": {"choice": "finalize_best_effort"}}],
            jev_points=[7, 10],
        )
        self.assertEqual(row["terminations"], ["finalize_best_effort"])
        self.assertIn("termination_finalize", row["fallbacks"])
        self.assertEqual(row["sufficiency_checks"], 2)
        history = jev.calls[2]["state"]["sufficiency_history"]
        self.assertEqual([h["alignment_probability"] for h in history], [0.2, 0.3])

    def test_termination_continue_raises_check_cap(self):
        rejected = {"evidence_aligned": {"noul": 0.2}}
        keep_going = {"termination": {"choice": "continue_retrieval"}}
        row, _ = self.run_item(
            [message(LEDGER)] * 4 + [message(ANSWER)],
            [rejected, rejected, keep_going, rejected, keep_going, {"evidence_aligned": {"noul": 0.9}}],
            jev_points=[7, 10],
        )
        self.assertEqual(row["sufficiency_checks"], 4)
        self.assertTrue(row["evidence_approved"])

    def test_recovery_actions_filtered(self):
        actions = controller.available_recovery_actions(n_candidate_files=1, termination_enabled=True)
        self.assertNotIn("switch_source_file", actions)
        self.assertNotIn("finalize_best_effort", actions)
        jev = FakeJev([{"recovery_action": {"choice": "switch_source_file"}}])
        with self.assertRaises(ValueError):
            controller.choose_recovery(jev, question="q", interpretation=None, ledger=None, trigger="t",
                                       tool_history=[], turns_left=5, candidate_files=["a"], actions=actions)
        self.assertNotIn("switch_source_file", jev.calls[0]["questions"]["recovery_action"]["criteria"])

    def test_code_recheck_mismatch_triggers_recompute_before_jev(self):
        inconsistent = ANSWER.replace("<answer>2602</answer>", "<answer>2600</answer>")
        row, jev = self.run_item(
            [message(LEDGER), message(inconsistent), message(ANSWER)],
            [{"evidence_aligned": {"noul": 0.9}},
             {"computation_conforms": {"noul": 0.9}, "format_conforms": {"noul": 0.9}}],
            jev_points=[7, 8],
        )
        self.assertEqual(row["rechecks"], ["mismatch", "ok"])
        self.assertEqual(row["predicted_answer"], "2602")
        self.assertEqual(len(jev.calls), 2)

    def test_verification_rejection_triggers_one_recompute(self):
        wrong = ANSWER.replace("<answer>2602</answer>", "<answer>2602 million dollars</answer>")
        row, _ = self.run_item(
            [message(LEDGER), message(wrong), message(ANSWER)],
            [{"evidence_aligned": {"noul": 0.9}},
             {"computation_conforms": {"noul": 0.9}, "format_conforms": {"noul": 0.1}}],
            jev_points=[7, 8],
        )
        self.assertEqual(row["verifications"], 1)
        self.assertEqual(row["predicted_answer"], "2602")

    def test_code_only_recomputes_without_jev(self):
        wrong = ANSWER.replace("<answer>2602</answer>", "<answer>2600</answer>")
        row, jev = self.run_item([message(LEDGER), message(wrong), message(ANSWER)], [],
                                 jev_points=[8], verification_backend="none")
        self.assertEqual(row["hard"], 1)
        self.assertEqual(row["rechecks"], ["mismatch", "ok"])
        self.assertEqual(row["verifications"], 0)
        self.assertEqual(len(jev.calls), 0)

    def test_llm_verification_rejects_and_uses_same_repair(self):
        verdict = message('{"answers":{"computation_conforms":{"noul":0.9},"format_conforms":{"noul":0.1}}}')
        wrong = ANSWER.replace("<answer>2602</answer>", "<answer>2602 million dollars</answer>")
        row, jev = self.run_item([message(LEDGER), message(wrong), verdict, message(ANSWER)], [],
                                 jev_points=[8], verification_backend="llm")
        self.assertEqual(row["hard"], 1)
        self.assertEqual(row["llm_verification_calls"], 1)
        self.assertEqual(row["verifications"], 1)
        self.assertEqual(row["verification_errors"], 0)
        self.assertEqual(len(jev.calls), 0)

    def test_llm_verification_invalid_output_is_visible(self):
        row, jev = self.run_item([message(LEDGER), message(ANSWER), message('not json')], [],
                                 jev_points=[8], verification_backend="llm")
        self.assertEqual(row["verification_errors"], 1)
        self.assertEqual(row["jev_errors"], 0)
        self.assertIn("verification_llm_error_accepted", row["fallbacks"])

    def test_no_verifier_no_recheck_control(self):
        wrong = ANSWER.replace("<answer>2602</answer>", "<answer>2600</answer>")
        row, jev = self.run_item([message(LEDGER), message(wrong)], [],
                                 jev_points=[], verification_backend="none", code_recheck=False)
        self.assertEqual(row["predicted_answer"], "2600")
        self.assertEqual(row["rechecks"], [])
        self.assertEqual(row["verifications"], 0)

    def test_llm_verifier_meters_usage_and_receives_same_state(self):
        from skillopt.envs.officeqa.metrics import new_cost
        import json
        state_calls = []
        def fake_chat(**kwargs):
            state_calls.append(kwargs["messages"])
            return message('{"answers":{"computation_conforms":{"noul":0.9},"format_conforms":{"noul":0.8}}}'), {"prompt_tokens":100,"completion_tokens":20,"total_tokens":120}
        cost, trace = new_cost(), []
        client = rollout._LLMVerifier(cost, trace, 200)
        jev = FakeJev([{"computation_conforms":{"noul":0.9},"format_conforms":{"noul":0.8}}])
        kwargs = dict(question="q", interpretation=None, ledger={"observations":[]}, computation={}, final_answer="1", threshold=0.6)
        with patch.object(rollout, "chat_target_messages", side_effect=fake_chat):
            decision = controller.verify_result(client, **kwargs)
        controller.verify_result(jev, **kwargs)
        self.assertEqual(json.loads(state_calls[0][1]["content"]), jev.calls[0])
        self.assertEqual(cost["llm_calls"], 1)
        self.assertEqual(cost["llm_prompt_tokens"], 100)
        self.assertTrue(decision["accepted"])

    def test_llm_verifier_repairs_only_missing_trailing_braces(self):
        from skillopt.envs.officeqa.metrics import new_cost
        import json
        text = '{"answers":{"a":{"noul":1.0},"b":{"noul":0.25}}'
        trace = []
        client = rollout._LLMVerifier(new_cost(), trace, 200)
        with patch.object(rollout, "_chat", return_value=message(text)) as chat:
            raw = client.decide(state={}, questions={"a": {}, "b": {}})
        self.assertEqual(raw["answers"]["b"]["noul"], 0.25)
        self.assertEqual(trace[0]["response"], text)
        self.assertEqual(trace[0]["syntax_repair"], {"appended_suffix": "}"})
        self.assertEqual(chat.call_count, 1)
        for invalid in ('{"answers":{"a":{"noul":',
                        '{"answers":{"a":{"noul":0.5} "b":{"noul":1}}}',
                        '{"answers":{"a":{"noul":2}}'):
            with self.subTest(invalid=invalid), patch.object(rollout, "_chat", return_value=message(invalid)):
                with self.assertRaises((ValueError, KeyError)):
                    client.decide(state={}, questions={"a": {}})


if __name__ == "__main__":
    unittest.main()
