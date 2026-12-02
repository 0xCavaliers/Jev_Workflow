"""Offline regression checks for SpreadsheetBench accounting and resumable codegen."""
import json
import time
import zipfile
from types import SimpleNamespace
from unittest.mock import Mock

import openpyxl
import pytest

from skillopt.envs.spreadsheetbench import codegen_agent as agent
from skillopt.envs.spreadsheetbench import metrics, rollout
from skillopt.envs.spreadsheetbench.adapter import SpreadsheetBenchAdapter


def workbook(path, value=1, sheet="Sheet1"):
    wb = openpyxl.Workbook()
    wb.active.title = sheet
    wb.active["A1"] = value
    wb.save(path)
    wb.close()
    return str(path)


def test_target_range_quotes_overlap_and_large_range():
    assert metrics._target_cells("'Bob''s, sheet'!A1:A2,'Bob''s, sheet'!A2", "x") == [
        ("Bob's, sheet", "A1"), ("Bob's, sheet", "A2")]
    assert len(metrics._target_cells("A:A", "Sheet1")) == metrics._MAX_TARGET_CELLS + 1
    with pytest.raises(ValueError):
        metrics._target_cells("A0", "Sheet1")


@pytest.mark.parametrize("cached", [False, True])
def test_formula_cache_distinguished_from_formula_presence(tmp_path, cached):
    ip = workbook(tmp_path / "input.xlsx")
    pred = workbook(tmp_path / "pred.xlsx", "=1+1")
    if cached:
        with zipfile.ZipFile(pred) as z:
            entries = {name: z.read(name) for name in z.namelist()}
        sheet = entries["xl/worksheets/sheet1.xml"]
        # openpyxl may serialize an empty value with either XML spelling.
        for empty_value in (b"<v></v>", b"<v/>", b"<v />"):
            sheet = sheet.replace(empty_value, b"<v>2</v>")
        assert b"<v>2</v>" in sheet
        entries["xl/worksheets/sheet1.xml"] = sheet
        with zipfile.ZipFile(pred, "w") as z:
            for name, data in entries.items():
                z.writestr(name, data)
    stats = metrics.target_stats(ip, pred, "A1")
    assert stats["target_formula_cells"] == 1
    assert stats["target_uncached_formula_cells"] == int(not cached)
    assert stats["target_empty_cells"] == int(not cached)
    assert stats["target_diagnostics_status"] == "complete"


def test_diagnostics_unchanged_missing_sheet_and_safe_skip(tmp_path):
    ip = workbook(tmp_path / "input.xlsx", sheet="Original")
    pred = workbook(tmp_path / "pred.xlsx", sheet="Original")
    stats = metrics.target_stats(ip, pred, "A1")
    assert stats["target_unchanged_cells"] == 1
    assert metrics.target_stats(ip, pred, "Missing!A1")["target_missing_sheet"]
    assert metrics.target_stats(ip, pred, "A:A")["target_diagnostics_status"] == "range_too_large"
    (tmp_path / "pred.xlsx").write_text("broken workbook")
    assert metrics.target_stats(ip, pred, "A1")["target_diagnostics_status"] == "error"


@pytest.mark.parametrize("responses_api", [False, True])
def test_native_backend_usage_normalization(monkeypatch, responses_api):
    response = SimpleNamespace(
        usage=SimpleNamespace(input_tokens=11, output_tokens=7, prompt_tokens=11, completion_tokens=7),
        output_text="answer", choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))])
    create = Mock(return_value=response)
    client = SimpleNamespace(responses=SimpleNamespace(create=create),
                             chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(agent, "_needs_responses_api", lambda _: responses_api)
    monkeypatch.setattr(agent, "_llm_call_with_retry", lambda fn, timeout: fn(timeout))
    monkeypatch.setattr(agent, "tracker", Mock())
    cost = metrics.new_cost()
    assert agent._target_call(client, "test", [], 20, 10, cost) == "answer"
    assert (cost["llm_calls"], cost["llm_prompt_tokens"], cost["llm_completion_tokens"]) == (1, 11, 7)
    assert cost["llm_call_errors"] == 0


def test_failed_calls_and_executions_are_counted(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("offline failure")
    monkeypatch.setattr(agent, "chat_target_messages", fail)
    monkeypatch.setattr(agent, "run_generated_code", fail)
    cost = metrics.new_cost()
    with pytest.raises(RuntimeError):
        agent._target_call(None, "test", [], 20, 10, cost)
    with pytest.raises(RuntimeError):
        agent._run_code("", "", "", 10, cost)
    assert cost["llm_calls"] == cost["llm_call_errors"] == 1
    assert cost["exec_runs"] == cost["exec_errors"] == 1


def test_summary_reports_cost_coverage_without_fabricating_missing_usage():
    cost = metrics.new_cost()
    metrics.add_llm(cost, {"prompt_tokens": 10, "completion_tokens": 5}, 2)
    metrics.add_exec(cost, True, 1)
    metered = {**metrics.finalize(cost, time.monotonic()), "id": "1", "hard": 1, "soft": 1}
    missing = {"id": "2", "hard": 0, "soft": 0, "phase": "timeout"}
    result = metrics.summarize([metered, missing], batch_wall_time_s=3, workers=2)
    assert result["n_tasks_with_cost"] == 1
    assert result["quality"]["hard"] == .5
    assert result["cost_per_task"]["llm_total_tokens"] == 15
    assert result["stability"]["timeouts"] == 1
    assert result["time"]["batch_wall_time_scope"] == "current_invocation"
    assert metrics.summarize([])["cost_per_task"]["llm_calls"] is None


def test_adapter_resumes_partial_jsonl_and_persists_each_completion(tmp_path, monkeypatch):
    path = tmp_path / "results.jsonl"
    old = {"id": "1", "hard": 1, "soft": 1}
    path.write_text(json.dumps(old) + '\n{"id":')
    calls = []
    def process(item, *args):
        calls.append(item["id"])
        return {"id": item["id"], "hard": 1, "soft": 1,
                **metrics.finalize(metrics.new_cost(), time.monotonic())}
    monkeypatch.setattr(rollout, "process_one_codegen", process)
    real_wait = rollout.wait
    waits = []
    def wait_one(futures, **kwargs):
        if waits:
            # A previous completion must be on disk before the next wait.
            assert len(path.read_text().splitlines()) >= 2
        waits.append(True)
        future = next(iter(futures))
        real_wait([future], return_when=rollout.FIRST_COMPLETED)
        return {future}, set(futures) - {future}
    monkeypatch.setattr(rollout, "wait", wait_one)
    adapter = SpreadsheetBenchAdapter(mode="multi", workers=1)
    items = [{"id": str(i)} for i in (1, 2, 3)]
    rows = adapter.rollout(items, "skill", str(tmp_path))
    assert calls == ["2", "3"]
    assert {r["id"] for r in rows} == {"1", "2", "3"}
    assert len(path.read_text().splitlines()) == 3
    summary = json.loads((tmp_path / "metrics_summary.json").read_text())
    assert summary["n_tasks"] == 3 and summary["n_tasks_with_cost"] == 2
    adapter.rollout(items, "skill", str(tmp_path))
    assert calls == ["2", "3"]


@pytest.mark.parametrize("correct", [False, True])
def test_multi_runtime_repair_counts_without_gold_feedback(tmp_path, monkeypatch, correct):
    root = tmp_path / "data" / "spreadsheet" / "toy"
    root.mkdir(parents=True)
    for no in (1, 2):
        workbook(root / f"{no}_toy_input.xlsx", no)
        workbook(root / f"{no}_toy_answer.xlsx", 10)
    monkeypatch.setattr(agent, "get_target_backend", lambda: "openai_compatible")
    monkeypatch.setattr(agent, "is_target_exec_backend", lambda: False)
    monkeypatch.setattr(rollout, "is_target_exec_backend", lambda: False, raising=False)
    monkeypatch.setattr(agent.time, "sleep", lambda _: None)
    code = ("import openpyxl\nwb=openpyxl.load_workbook(INPUT_PATH)\n"
            f"wb.active['A1']={10 if correct else 99}\nwb.save(OUTPUT_PATH)\n")
    mock_call = Mock(side_effect=[("```python\nraise ValueError('repair me')\n```",
                                  {"prompt_tokens": 10, "completion_tokens": 5}),
                                 (f"```python\n{code}\n```",
                                  {"prompt_tokens": 20, "completion_tokens": 8})])
    monkeypatch.setattr(agent, "chat_target_messages", mock_call)
    item = {"id": "toy", "instruction": "Write ten into A1", "instruction_type": "Cell-Level",
            "answer_position": "Sheet1!A1", "spreadsheet_path": "spreadsheet/toy"}
    row = rollout.process_one_codegen(item, str(tmp_path / "data"), str(tmp_path / "out"),
                                      "skill", mode="multi", max_turns=4)
    assert row["llm_calls"] == row["n_turns"] == mock_call.call_count == 2, row
    assert row["llm_total_tokens"] == 43
    assert row["exec_runs"] == 3 and row["exec_errors"] == 1, row
    assert row["n_cases"] == 2 and row["hard"] == int(correct), row
    assert row["soft"] == int(correct)
    # Even a wrong workbook ends the LLM loop after successful execution.
    assert row["target_diagnostics_status"] == "complete"


def test_missing_inputs_still_have_cost_fields(tmp_path):
    row = rollout.process_one_codegen({"id": "missing", "instruction": "x"},
                                      str(tmp_path), str(tmp_path / "out"), "skill")
    assert row["fail_reason"] == "no-test-cases"
    assert row["llm_calls"] == row["exec_runs"] == 0


@pytest.mark.parametrize("api_failure", [False, True])
def test_early_agent_failure_retains_accounting(tmp_path, monkeypatch, api_failure):
    root = tmp_path / "spreadsheet" / "toy"
    root.mkdir(parents=True)
    workbook(root / "1_toy_input.xlsx")
    workbook(root / "1_toy_answer.xlsx", 10)
    monkeypatch.setattr(agent, "get_target_backend", lambda: "openai_compatible")
    monkeypatch.setattr(agent.time, "sleep", lambda _: None)
    call = Mock(side_effect=RuntimeError("offline API error")) if api_failure else Mock(
        return_value=("", {"prompt_tokens": 7, "completion_tokens": 0}))
    monkeypatch.setattr(agent, "chat_target_messages", call)
    row = rollout.process_one_codegen({"id": "toy", "instruction": "Write ten"},
                                      str(tmp_path), str(tmp_path / "out"), "skill", mode="single")
    assert row["llm_calls"] == 1 and row["exec_runs"] == 0
    assert row["llm_call_errors"] == int(api_failure)
    assert row["no_code_turns"] == int(not api_failure)
    assert row["hard"] == 0 and row["wall_time_s"] >= 0
    assert row["fail_reason"].startswith("llm-call-failed" if api_failure else "empty-code-block")


def test_react_loop_counts_llm_probe_write_and_solution_runs(tmp_path, monkeypatch):
    from skillopt.envs.spreadsheetbench import react_agent

    inp = workbook(tmp_path / "in.xlsx", 3)
    out = str(tmp_path / "out.xlsx")
    solution = f"import openpyxl\nwb = openpyxl.load_workbook({inp!r})\nwb.active['B1'] = 6\nwb.save({out!r})\n"

    def call(name, args, i):
        return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

    replies = [
        [call("bash", {"cmd": "python -c \"print(1)\""}, 0)],
        [call("bash", {"cmd": "python -c \"raise SystemExit(2)\""}, 1), call("bash", {"cmd": "ls"}, 2)],
        [call("write_file", {"path": "solution.py", "content": solution}, 3)],
        [call("bash", {"cmd": "python solution.py"}, 4)],
        [],
    ]

    def fake_chat(**kwargs):
        tool_calls = replies.pop(0)
        return SimpleNamespace(content="done", tool_calls=tool_calls), {"prompt_tokens": 100, "completion_tokens": 10}

    monkeypatch.setattr(react_agent, "chat_target_messages", fake_chat)
    cost = metrics.new_cost()
    result = react_agent._react_loop("s", "u", str(tmp_path), 30, 100, cost=cost)
    assert (cost["llm_calls"], cost["llm_prompt_tokens"], cost["llm_completion_tokens"]) == (5, 500, 50)
    assert (cost["react_llm_turns"], cost["react_tool_calls"], cost["react_probe_calls"]) == (5, 5, 2)
    assert (cost["react_probe_errors"], cost["react_blocked_calls"], cost["react_write_calls"]) == (1, 1, 1)
    assert (cost["react_solution_runs"], cost["exec_runs"], cost["exec_errors"]) == (1, 1, 0)
    assert (cost["react_first_solution_turn"], cost["react_stop"]) == (3, "no_tool_call")
    assert result["n_turns"] == 5
    summary = metrics.summarize([{"hard": 1, **metrics.finalize(cost, time.monotonic())}])
    assert summary["react"]["probe_calls_per_task"] == 2
    assert summary["react"]["stop_reasons"] == {"no_tool_call": 1}


def test_react_llm_failure_is_counted(tmp_path, monkeypatch):
    from skillopt.envs.spreadsheetbench import react_agent

    def boom(**kwargs):
        raise RuntimeError("api down")

    monkeypatch.setattr(react_agent, "chat_target_messages", boom)
    cost = metrics.new_cost()
    with pytest.raises(RuntimeError):
        react_agent._react_loop("s", "u", str(tmp_path), 30, 100, cost=cost)
    assert (cost["llm_calls"], cost["llm_call_errors"]) == (1, 1)
    assert metrics.fail_category({"fail_reason": "agent-error: RuntimeError: api down"}) == "llm_or_runtime_error"


def test_react_agent_gets_relative_paths_and_output_is_copied_out(tmp_path, monkeypatch):
    from pathlib import Path

    task = tmp_path / "data" / "spreadsheet" / "t1"
    task.mkdir(parents=True)
    workbook(task / "1_t1_input.xlsx", 1)
    workbook(task / "1_t1_answer.xlsx", 2)
    seen = {}

    def fake_react(**kwargs):
        seen.update(kwargs)
        work = Path(kwargs["work_dir"])
        wb = openpyxl.load_workbook(work / kwargs["input_path"])  # input copied into the work dir
        wb.active["A1"] = 2
        wb.save(work / kwargs["output_path"])
        return {"conversation": [], "n_turns": 1}

    monkeypatch.setattr(rollout, "run_react", fake_react)
    item = {"id": "t1", "instruction": "set 2", "answer_position": "A1",
            "instruction_type": "Cell-Level Manipulation"}
    res = rollout.process_one(item, str(tmp_path / "data"), str(tmp_path / "out"), "", 5)
    assert (seen["input_path"], seen["output_path"]) == ("1_t1_input.xlsx", "1_pred.xlsx")
    assert not Path(seen["work_dir"]).exists()  # temp dir cleaned up
    assert res["hard"] == 1 and (tmp_path / "out/predictions/t1/1_pred.xlsx").exists()
    assert res["llm_calls"] == 0 and res["target_cells"] == 1


def test_auto_verify_resolves_relative_output_path(tmp_path):
    from skillopt.envs.spreadsheetbench.react_agent import _auto_verify

    workbook(tmp_path / "1_pred.xlsx", 5)
    (tmp_path / "solution.py").write_text('INPUT_PATH = "in.xlsx"\nOUTPUT_PATH = "1_pred.xlsx"\n')
    assert "Output file exists" in _auto_verify(str(tmp_path))
