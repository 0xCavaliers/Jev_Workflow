from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import openpyxl

from skillopt.envs.spreadsheet_jev_ctrl import gate as G
from skillopt.envs.spreadsheetbench import codegen_agent
from skillopt.envs.spreadsheetbench.metrics import finalize, new_cost


def workbook(path, values: dict, formulas: dict | None = None):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    for cell, value in values.items():
        ws[cell] = value
    for cell, formula in (formulas or {}).items():
        ws[cell] = formula
    wb.save(path)


class FakeJev:
    def __init__(self, p=0.9, error=None):
        self.p, self.error, self.calls = p, error, []

    def decide(self, *, state, questions):
        self.calls.append(state)
        if self.error:
            raise self.error
        return {"answers": {"output_acceptable": {"noul": self.p}}, "usage": {"input_tokens": 400, "output_tokens": 5}}


class GateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.inp, self.good, self.empty, self.formula = (str(d / n) for n in ("in.xlsx", "good.xlsx", "empty.xlsx", "f.xlsx"))
        workbook(self.inp, {"A1": 1, "A2": 2})
        workbook(self.good, {"A1": 1, "A2": 2, "B1": 10, "B2": 20})
        workbook(self.empty, {"A1": 1, "A2": 2})
        workbook(self.formula, {"A1": 1, "A2": 2}, {"B1": "=A1*10", "B2": "=A2*10"})

    def tearDown(self):
        self.tmp.cleanup()

    def test_evidence_never_needs_gold_and_counts_cells(self):
        ev = G.collect_evidence(self.inp, self.formula, "B1:B2")
        self.assertEqual((ev["target_cells"], ev["target_empty_cells"], ev["target_uncached_formula_cells"]), (2, 2, 2))
        self.assertTrue(ev["sample"][0]["output_is_formula"])
        ev = G.collect_evidence(self.inp, self.good, "B1:B2")
        self.assertEqual((ev["target_empty_cells"], ev["sample"][0]["output_value"]), (0, "10"))

    def test_code_rule(self):
        self.assertEqual(G.code_rule(G.collect_evidence(self.inp, self.good, "B1:B2")), (True, "ok"))
        self.assertEqual(G.code_rule(G.collect_evidence(self.inp, self.empty, "B1:B2"))[1], "target_all_empty")
        self.assertEqual(G.code_rule(G.collect_evidence(self.inp, self.formula, "B1:B2"))[1], "uncached_formula_in_target")

    def test_jev_gate_records_cost_and_respects_budget(self):
        cost = new_cost()
        jev = FakeJev(p=0.2)
        gate = G.OutputGate(mode="jev", item={"instruction": "multiply"}, input_path=self.inp,
                            answer_position="B1:B2", cost=cost, client=jev, threshold=0.5, max_revisions=1)
        accept, feedback = gate(self.formula, "code", 0)
        self.assertFalse(accept)
        self.assertIn("formula with no computed value", feedback)
        self.assertEqual((cost["jev_calls"], cost["jev_input_tokens"]), (1, 400))
        self.assertEqual(set(jev.calls[0]), {"instruction", "output_evidence"})
        accept, _ = gate(self.formula, "code", 1)  # budget used: accepted without another Jev call
        self.assertTrue(accept)
        self.assertEqual(cost["jev_calls"], 1)
        self.assertEqual([c["reason"] for c in cost["gate_checks"]], ["jev", "revision_budget_used"])
        row = finalize(cost, 0.0)
        self.assertEqual(len(row["gate_checks"]), 2)

    def test_jev_error_accepts(self):
        cost = new_cost()
        gate = G.OutputGate(mode="jev", item={}, input_path=self.inp, answer_position="B1:B2", cost=cost,
                            client=FakeJev(error=RuntimeError("down")))
        self.assertTrue(gate(self.empty, "code", 0)[0])
        self.assertEqual((cost["jev_calls"], cost["jev_call_errors"]), (1, 1))

    def test_llm_gate_uses_same_question_and_counts_llm_cost(self):
        from skillopt.envs.spreadsheetbench import codegen_agent as agent
        prompts = []

        def fake_call(client, deployment, messages, max_tokens, timeout, cost):
            prompts.append(messages[0]["content"])
            cost["llm_calls"] += 1
            return '{"output_acceptable": false}'

        cost = new_cost()
        with patch.object(agent, "_target_call", side_effect=fake_call), \
                patch.object(agent, "get_target_backend", return_value="openai_compatible"), \
                patch.object(agent, "_get_deployment", return_value="m"):
            gate = G.OutputGate(mode="llm", item={"instruction": "multiply"}, input_path=self.inp,
                                answer_position="B1:B2", cost=cost)
            self.assertFalse(gate(self.formula, "code", 0)[0])
        self.assertIn(G._QUESTION, prompts[0])
        self.assertEqual((cost["llm_calls"], cost["gate_llm_calls"], cost["jev_calls"]), (1, 1, 0))
        self.assertEqual(cost["gate_checks"][0]["reason"], "llm")


class RunMultiGateTests(unittest.TestCase):
    def test_rejection_triggers_one_revision_then_stops(self):
        replies = iter(["```python\nprint(1)\n```", "```python\nprint(2)\n```"])
        decisions = iter([(False, "fix it"), (True, "")])
        calls = []

        def gate(path, code, used):
            calls.append(used)
            return next(decisions)

        with tempfile.TemporaryDirectory() as d:
            inp = str(Path(d) / "in.xlsx"); workbook(inp, {"A1": 1})
            with patch.object(codegen_agent, "_target_call", side_effect=lambda *a, **k: next(replies)), \
                    patch.object(codegen_agent, "_run_code", return_value=(True, "")), \
                    patch.object(codegen_agent, "get_target_backend", return_value="openai_compatible"), \
                    patch.object(codegen_agent, "is_target_exec_backend", return_value=False), \
                    patch.object(codegen_agent.time, "sleep"):
                out = codegen_agent.run_multi("do it", inp, str(Path(d) / "out.xlsx"), max_turns=5,
                                              task_timeout=0, output_gate=gate)
        self.assertEqual(calls, [0, 1])
        self.assertEqual(out["n_turns"], 2)
        self.assertEqual([m["content"] for m in out["conversation"] if m.get("gate")], ["fix it"])

    def test_no_gate_is_baseline(self):
        replies = iter(["```python\nprint(1)\n```"])
        with tempfile.TemporaryDirectory() as d:
            inp = str(Path(d) / "in.xlsx"); workbook(inp, {"A1": 1})
            with patch.object(codegen_agent, "_target_call", side_effect=lambda *a, **k: next(replies)), \
                    patch.object(codegen_agent, "_run_code", return_value=(True, "")), \
                    patch.object(codegen_agent, "get_target_backend", return_value="openai_compatible"), \
                    patch.object(codegen_agent, "is_target_exec_backend", return_value=False), \
                    patch.object(codegen_agent.time, "sleep"):
                out = codegen_agent.run_multi("do it", inp, str(Path(d) / "out.xlsx"), max_turns=5, task_timeout=0)
        self.assertEqual(out["n_turns"], 1)


if __name__ == "__main__":
    unittest.main()


class InterpretTests(unittest.TestCase):
    SKILL = Path(__file__).resolve().parents[1] / "ckpt/spreadsheetbench/gpt5.5_skill.md"

    def test_every_category_finds_its_skill_rules(self):
        from skillopt.envs.spreadsheet_jev_ctrl.interpret import CATEGORIES, skill_rules
        rules = skill_rules(self.SKILL.read_text())
        self.assertEqual(set(rules), set(CATEGORIES))
        self.assertTrue(all(rules[k] for k in rules))

    def test_jev_choice_becomes_prompt_guidance_and_cost(self):
        from skillopt.envs.spreadsheet_jev_ctrl.interpret import TaskInterpreter

        class ChoiceJev:
            def __init__(self, answer=None, error=None):
                self.answer, self.error, self.calls = answer, error, []

            def decide(self, *, state, questions):
                self.calls.append((state, questions))
                if self.error:
                    raise self.error
                return {"answers": {"task_category": {"choice": self.answer}}, "usage": {"input_tokens": 300}}

        with tempfile.TemporaryDirectory() as d:
            inp = str(Path(d) / "in.xlsx"); workbook(inp, {"A1": "id", "A2": 1})
            jev = ChoiceJev("lookup")
            cost = new_cost()
            text = TaskInterpreter(jev, self.SKILL.read_text())({"instruction": "find", "instruction_type": "Cell-Level Manipulation"},
                                                               inp, "B2", cost)
            self.assertTrue(text.startswith("# Task category\nlookup:"))
            self.assertIn("For INDEX/MATCH problems", text)
            state, questions = jev.calls[0]
            self.assertEqual(set(state), {"instruction", "instruction_type", "answer_position", "workbook_preview"})
            self.assertEqual(len(questions["task_category"]["criteria"]), 7)
            self.assertEqual((cost["jev_calls"], cost["jev_input_tokens"], cost["interpretation"]["category"]), (1, 300, "lookup"))
            cost = new_cost()
            self.assertEqual(TaskInterpreter(ChoiceJev(error=RuntimeError("x")), self.SKILL.read_text())({}, inp, "B2", cost), "")
            self.assertEqual(cost["jev_call_errors"], 1)

    def test_guidance_reaches_llm_prompt_only_when_given(self):
        from skillopt.envs.spreadsheetbench.codegen_agent import _build_user
        with tempfile.TemporaryDirectory() as d:
            inp = str(Path(d) / "in.xlsx"); workbook(inp, {"A1": 1})
            base = _build_user("do", inp, "", "B1")
            self.assertNotIn("# Task category", base)
            self.assertIn("# Task category\nx", _build_user("do", inp, "", "B1", task_guidance="# Task category\nx"))


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Data"
        ws.append(["Name", "Score", "Pass"])
        for i in range(1, 41):
            ws.append([f"p{i}", i, None])
        ws["E1"] = "=SUM(B2:B41)"
        wb.create_sheet("Lookup").append(["k", "v"])
        wb.save(self.d / "in.xlsx")

    def tearDown(self):
        self.tmp.cleanup()

    def controller(self, client):
        from skillopt.envs.spreadsheet_jev_ctrl.probe import ProbeController
        return ProbeController(client, item={"instruction": "mark pass", "instruction_type": "Cell-Level Manipulation"},
                               work_dir=str(self.d), input_name="in.xlsx", output_name="out.xlsx",
                               answer_position="'Data'!C2:C41", cost=new_cost())

    def test_menu_and_every_inspection_runs(self):
        ctrl = self.controller(None)
        menu = ctrl.options()
        self.assertEqual(list(menu)[:2], ["workbook_overview", "answer_area"])
        overview = ctrl.run("workbook_overview")
        self.assertIn("Sheet 'Data': 41 rows x 5 columns", overview)
        self.assertIn("Sheet 'Lookup'", overview)
        self.assertIn("E='=SUM(B2:B41)'", overview)  # whole formula, not cut
        self.assertIn("Overview of sheet 'Data' (41x5)", menu["overview_1"])
        self.assertNotIn("output_check", menu)  # no output saved yet
        for key in menu:
            self.assertTrue(ctrl.run(key))
        self.assertIn("*C=", ctrl.run("answer_area"))
        self.assertIn("E1: '=SUM(B2:B41)'", ctrl.run("formulas_1"))
        self.assertIn("rows 41-41", ctrl.run("rows_1"))  # the loop above showed 11-40; paging advances

    def test_jev_choice_replaces_command_and_records_cost(self):
        class Pick:
            def __init__(self):
                self.calls = []

            def decide(self, *, state, questions):
                self.calls.append((state, questions))
                return {"answers": {"next_inspection": {"choice": "formulas_1", "probabilities": {"formulas_1": 0.8}}},
                        "usage": {"input_tokens": 500, "output_tokens": 7}}

        jev = Pick()
        ctrl = self.controller(jev)
        obs = ctrl("python -c 'print(1)'", "")
        self.assertTrue(obs.startswith("[controller inspection: Existing formulas in sheet 'Data'"))
        self.assertNotIn("formulas_1", ctrl.options())  # used once
        state, questions = jev.calls[0]
        self.assertEqual(set(state), {"instruction", "instruction_type", "answer_position", "sheets",
                                      "inspections_so_far", "latest_solution_run"})
        self.assertIn("answer_area", questions["next_inspection"]["criteria"])
        self.assertIsNone(ctrl("python -c 'x'", ""))  # Jev repeats a used option -> invalid -> fallback
        self.assertEqual(len(jev.calls[1][0]["inspections_so_far"]), 1)
        self.assertEqual((ctrl.cost["jev_calls"], ctrl.cost["jev_input_tokens"]), (2, 500))
        self.assertEqual(ctrl.cost["probe_choices"][0]["key"], "formulas_1")

    def test_commands_that_write_run_as_baseline(self):
        jev = FakeJev()
        ctrl = self.controller(jev)
        self.assertIsNone(ctrl("python - <<'PY'\nimport openpyxl\nwb=openpyxl.load_workbook('in.xlsx')\nwb.save('out.xlsx')\nPY", ""))
        self.assertEqual((jev.calls, ctrl.cost["probe_choices"][0]["skipped"]), ([], "writes_file"))

    def test_jev_error_falls_back_to_llm_command(self):
        ctrl = self.controller(FakeJev(error=RuntimeError("down")))
        self.assertIsNone(ctrl("python -c 'print(1)'", ""))
        self.assertEqual(ctrl.cost["jev_call_errors"], 1)

    def test_react_loop_routes_inspections_but_runs_solution(self):
        import json as _json
        from types import SimpleNamespace
        from skillopt.envs.spreadsheetbench import react_agent

        def call(name, args, i):
            return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": _json.dumps(args)}}

        replies = [[call("bash", {"cmd": "python -c \"print('llm probe')\""}, 0)],
                   [call("write_file", {"path": "solution.py", "content": "print('ran')\n"}, 1)],
                   [call("bash", {"cmd": "python solution.py"}, 2)],
                   []]
        handled = []

        def handler(cmd, last):
            handled.append(cmd)
            return "[controller inspection: x]\nok"

        with patch.object(react_agent, "chat_target_messages",
                          side_effect=lambda **k: (SimpleNamespace(content="", tool_calls=replies.pop(0)), {})):
            cost = new_cost()
            out = react_agent._react_loop("s", "u", str(self.d), 10, 100, cost=cost, probe_handler=handler)
        self.assertEqual(handled, ["python -c \"print('llm probe')\""])
        self.assertTrue(out["conversation"][0]["controller"])
        self.assertTrue(out["conversation"][2]["obs"].startswith("ran"))
        self.assertEqual((cost["react_probe_calls"], cost["react_controller_probes"], cost["react_solution_runs"]),
                         (1, 1, 1))


class SequenceJev:
    """Returns the given Noul probabilities in order and records each state."""

    def __init__(self, probs, error=None):
        self.probs, self.error, self.states = list(probs), error, []

    def decide(self, *, state, questions):
        self.states.append(state)
        if self.error:
            raise self.error
        return {"answers": {"information_sufficient": {"noul": self.probs.pop(0)}},
                "usage": {"input_tokens": 100, "output_tokens": 3}}


class SufficiencyTests(unittest.TestCase):
    def gate(self, jev, **kw):
        from skillopt.envs.spreadsheet_jev_ctrl.sufficiency import SufficiencyGate
        return SufficiencyGate(jev, item={"instruction": "i", "instruction_type": "t"}, answer_position="B2",
                               cost=new_cost(), **kw)

    def test_decision_is_enforced_both_ways_until_first_write(self):
        from skillopt.envs.spreadsheet_jev_ctrl.sufficiency import INSPECT_MORE, WRITE_NOW
        jev = SequenceJev([0.2, 0.9])
        g = self.gate(jev)
        self.assertEqual(g.allow("write"), (False, INSPECT_MORE))  # first decision: not enough
        self.assertEqual(g.allow("probe"), (True, ""))
        g.observe("python -c 'x'", "out")
        self.assertEqual(jev.states[1]["inspections_so_far"], [{"command": "python -c 'x'", "output": "out"}])
        self.assertEqual(g.allow("probe"), (False, WRITE_NOW))  # now enough
        self.assertEqual(g.allow("write"), (True, ""))
        g.wrote_solution()
        self.assertEqual(g.allow("probe"), (True, ""))  # gate off after the first write
        self.assertEqual((g.cost["jev_calls"], g.cost["jev_input_tokens"]), (2, 200))
        self.assertEqual([(r["action"], r.get("forced", False)) for r in g.cost["sufficiency_rejections"]],
                         [("write", False), ("probe", False)])  # the allowed write is not an override

    def test_limits_and_errors_never_block(self):
        g = self.gate(SequenceJev([0.1] * 10), max_probes=5, max_rejections=2)
        self.assertFalse(g.allow("write")[0])
        g.observe("a", "1")  # an allowed inspection in between does not reset the count
        self.assertFalse(g.allow("write")[0])
        g.observe("b", "2")
        self.assertTrue(g.allow("write")[0])  # 2 refusals in the task: forced through
        self.assertTrue(g.cost["sufficiency_rejections"][-1]["forced"])
        g = self.gate(SequenceJev([0.1] * 10), max_probes=2)
        g.observe("a", "1"); g.observe("b", "2")
        self.assertTrue(g.allow("write")[0])  # max_probes reached: counts as enough
        self.assertEqual(g.cost["sufficiency_checks"][-1]["reason"], "max_probes")
        g = self.gate(SequenceJev([], error=RuntimeError("down")))
        self.assertTrue(g.allow("write")[0])
        self.assertEqual(g.cost["jev_call_errors"], 1)

    def test_react_loop_refuses_early_write_then_runs_after_inspection(self):
        import json as _json
        from types import SimpleNamespace
        from skillopt.envs.spreadsheetbench import react_agent

        def call(name, args, i):
            return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": _json.dumps(args)}}

        write = call("write_file", {"path": "solution.py", "content": "print('ran')\n"}, 0)
        replies = [[write], [call("bash", {"cmd": "python -c \"print('look')\""}, 1)], [write],
                   [call("bash", {"cmd": "python solution.py"}, 2)], []]
        with tempfile.TemporaryDirectory() as d, patch.object(
                react_agent, "chat_target_messages",
                side_effect=lambda **k: (SimpleNamespace(content="", tool_calls=replies.pop(0)), {})):
            g = self.gate(SequenceJev([0.2, 0.8]))
            out = react_agent._react_loop("s", "u", d, 10, 100, cost=g.cost, pre_write_gate=g)
        conv = out["conversation"]
        self.assertTrue(conv[0]["gated"])
        self.assertEqual(conv[1]["obs"], "look")
        self.assertTrue(conv[3]["obs"].startswith("ran"))
        self.assertEqual((g.cost["react_gated_calls"], g.cost["react_write_calls"], g.cost["react_first_solution_turn"]),
                         (1, 1, 3))


class VerifyNoulJev:
    def __init__(self, probs):
        self.probs, self.states = list(probs), []

    def decide(self, *, state, questions):
        self.states.append(state)
        return {"answers": {"output_complete": {"noul": self.probs.pop(0)}}, "usage": {"input_tokens": 50}}


class ReactVerifyTests(unittest.TestCase):
    def run_loop(self, probs, replies, max_rejections=2):
        import json as _json
        from types import SimpleNamespace
        from skillopt.envs.spreadsheet_jev_ctrl.verify import RunVerifier
        from skillopt.envs.spreadsheetbench import react_agent

        def call(name, args, i):
            return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": _json.dumps(args)}}

        script = "import shutil\nshutil.copy('in.xlsx', 'out.xlsx')\nprint('ran')\n"
        seq = [[call(*r, i)] if r else [] for i, r in enumerate(
            [("write_file", {"path": "solution.py", "content": script}) if x == "w" else
             ("bash", {"cmd": "python solution.py"}) if x == "r" else None for x in replies])]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = tmp.name
        workbook(str(Path(d) / "in.xlsx"), {"A1": 1})
        jev = VerifyNoulJev(probs)
        cost = new_cost()
        v = RunVerifier(jev, item={"instruction": "copy"}, input_path=str(Path(d) / "in.xlsx"),
                        output_path=str(Path(d) / "out.xlsx"), work_dir=d, answer_position="B1",
                        cost=cost, max_rejections=max_rejections)
        with patch.object(react_agent, "chat_target_messages",
                          side_effect=lambda **k: (SimpleNamespace(content="done", tool_calls=seq.pop(0)), {})):
            out = react_agent._react_loop("s", "u", d, 12, 100, cost=cost, post_run_gate=v)
        return out, cost, jev, seq

    def test_accept_ends_loop_after_the_run(self):
        out, cost, jev, left = self.run_loop([0.9], ["w", "r", "w", "r", None])
        self.assertEqual((cost["react_stop"], cost["react_solution_runs"], cost["jev_calls"]), ("verified", 1, 1))
        self.assertEqual(len(left), 3)  # the LLM's further turns never happen
        self.assertEqual(set(jev.states[0]), {"instruction", "instruction_type", "answer_position",
                                              "solution_script", "run_output", "output_evidence"})
        self.assertIn("shutil.copy", jev.states[0]["solution_script"])
        self.assertEqual(jev.states[0]["output_evidence"]["target_cells"], 1)

    def test_reject_refuses_stop_until_cap(self):
        out, cost, jev, left = self.run_loop([0.1, 0.2], ["w", "r", None, "r", None, None, None])
        self.assertEqual(cost["react_stop_refused"], 2)  # refused twice, third stop goes through
        self.assertEqual((cost["react_stop"], cost["react_solution_runs"]), ("no_tool_call", 2))
        refusals = [m for m in out["conversation"] if m.get("gated")]
        self.assertIn("not accepted yet", refusals[0]["content"])
        self.assertIn("1 target cells; 1 are empty", refusals[0]["content"])
        self.assertEqual([c["accept"] for c in cost["verify_checks"]], [False, False])

    def test_llm_decider_uses_same_question_and_counts_llm_cost(self):
        from skillopt.envs.spreadsheet_jev_ctrl import verify as V
        prompts = []

        def fake_chat(**kwargs):
            prompts.append(kwargs["messages"][0]["content"])
            return '{"output_complete": false}', {"prompt_tokens": 70, "completion_tokens": 5}

        with tempfile.TemporaryDirectory() as d, patch("skillopt.model.chat_target_messages", side_effect=fake_chat):
            workbook(str(Path(d) / "in.xlsx"), {"A1": 1})
            cost = new_cost()
            v = V.RunVerifier(None, item={"instruction": "x"}, input_path=str(Path(d) / "in.xlsx"),
                              output_path=str(Path(d) / "out.xlsx"), work_dir=d, answer_position="B1",
                              cost=cost, decider="llm")
            self.assertFalse(v.after_run("ran"))
            self.assertIsNotNone(v.on_stop())
        self.assertIn(V._QUESTION, prompts[0])
        self.assertEqual((cost["llm_calls"], cost["llm_prompt_tokens"], cost["verify_llm_calls"], cost["jev_calls"]),
                         (1, 70, 1, 0))
        self.assertEqual(cost["verify_checks"][0]["reason"], "llm")

    def test_no_run_means_baseline_stop(self):
        out, cost, jev, left = self.run_loop([], [None])
        self.assertEqual((cost["react_stop"], cost.get("react_stop_refused"), cost["jev_calls"]),
                         ("no_tool_call", None, 0))
