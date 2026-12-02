"""ReAct agent with bash tool for SpreadsheetBench evaluation.

Adapted from the original SpreadsheetBench react agent implementation.

Uses the unified ``skillopt.model`` router so SpreadsheetBench follows the same
backend selection as the rest of the framework.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time

from skillopt.model import chat_target_messages
from skillopt.prompts import load_prompt
from skillopt.envs.spreadsheetbench.executor import generated_code_env
from skillopt.envs.spreadsheetbench.metrics import add_exec, add_llm

# ── Tool schemas ─────────────────────────────────────────────────────────────

BASH_TOOL_CHAT = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": (
            "Run a Python command (python/python3 only) and receive stdout+stderr "
            "(truncated to 4000 chars)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "cmd": {"type": "string", "description": "Python command to execute."}
            },
            "required": ["cmd"],
        },
    },
}

BASH_TOOL_RESPONSES = {
    "type": "function",
    "name": "bash",
    "description": (
        "Run a Python command (python/python3 only) and receive stdout+stderr "
        "(truncated to 4000 chars)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "cmd": {"type": "string", "description": "Python command to execute."}
        },
        "required": ["cmd"],
    },
}

WRITE_FILE_TOOL_CHAT = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": (
            "Write content to a file. Use this instead of echo/cat for multi-line "
            "Python scripts to avoid shell escaping issues."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "File path to write (relative to working directory).",
                },
                "content": {
                    "type": "string",
                    "description": "File content to write.",
                },
            },
            "required": ["path", "content"],
        },
    },
}

WRITE_FILE_TOOL_RESPONSES = {
    "type": "function",
    "name": "write_file",
    "description": (
        "Write content to a file. Use this instead of echo/cat for multi-line "
        "Python scripts to avoid shell escaping issues."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "File path to write (relative to working directory).",
            },
            "content": {
                "type": "string",
                "description": "File content to write.",
            },
        },
        "required": ["path", "content"],
    },
}

# ── System prompt ─────────────────────────────────────────────────────────────


def _build_system(skill_content: str) -> str:
    if skill_content.strip():
        skill_section = f"## Skill\n{skill_content.strip()}\n\n"
    else:
        skill_section = ""
    return load_prompt("react_system", env="spreadsheetbench").format(
        critical_rules=load_prompt("critical_rules", env="spreadsheetbench"),
        skill_section=skill_section,
    )


def _build_user(
    instruction: str,
    input_path: str,
    output_path: str,
    instruction_type: str,
    answer_position: str,
    diagnostic_mode: bool = False,
    diagnostic_instruction: str = "",
    diagnostic_trace_context: str = "",
) -> str:
    parts = []
    if diagnostic_trace_context.strip():
        parts.append(
            "# Previous Codex Trace Snapshot\n"
            "This is a partial transcript from an earlier attempt. Use it as your current reasoning context.\n\n"
            f"{diagnostic_trace_context.strip()}"
        )
    parts.extend([
        f"# Instruction\n{instruction}",
        f"# Input file\n{input_path}",
        f"# Output file\n{output_path}",
    ])
    if instruction_type:
        parts.append(f"# Instruction type\n{instruction_type}")
    if answer_position:
        parts.append(f"# Answer position\n{answer_position}")
    if diagnostic_mode and diagnostic_instruction.strip():
        parts.append(f"# Training readout\n{diagnostic_instruction.strip()}")
    parts.append(
        "Manipulate the input spreadsheet according to the instruction "
        "and save the result to the output file."
    )
    return "\n\n".join(parts)


# ── File write (bypass shell escaping) ────────────────────────────────────────

def _write_file(path: str, content: str, work_dir: str) -> str:
    """Write content to a file, bypassing shell escaping issues."""
    try:
        full_path = os.path.join(work_dir, path) if not os.path.isabs(path) else path
        parent = os.path.dirname(full_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(full_path, "w") as f:
            f.write(content)
        return f"File written: {full_path} ({len(content)} chars)"
    except Exception as e:  # noqa: BLE001
        return f"[write_file error: {e}]"


# ── Auto-verification ─────────────────────────────────────────────────────────

def _auto_verify(work_dir: str) -> str:
    """Auto-verify output xlsx after solution.py runs."""
    import glob as _glob

    sol_path = os.path.join(work_dir, "solution.py")
    output_path = None
    if os.path.exists(sol_path):
        with open(sol_path) as f:
            for line in f:
                stripped = line.strip()
                if stripped.startswith("OUTPUT_PATH"):
                    try:
                        val = stripped.split("=", 1)[1].strip()
                        output_path = val.strip("'\"").strip()
                    except Exception:  # noqa: BLE001
                        pass
                    break

    if output_path and not os.path.isabs(output_path):
        output_path = os.path.join(work_dir, output_path)

    if not output_path or not os.path.exists(output_path):
        xlsx_files = [
            f for f in _glob.glob(os.path.join(work_dir, "*.xlsx"))
            if "_pred" in os.path.basename(f)
        ]
        if xlsx_files:
            output_path = xlsx_files[0]

    if not output_path or not os.path.exists(output_path):
        return (
            "\n\n[AUTO-VERIFY] WARNING: Output file not found! "
            "Make sure OUTPUT_PATH is correct and wb.save(OUTPUT_PATH) is called."
        )

    try:
        import openpyxl

        wb_formula = openpyxl.load_workbook(output_path, data_only=False)
        wb_value = openpyxl.load_workbook(output_path, data_only=True)
        lines = [f"\n\n[AUTO-VERIFY] Output file exists: {output_path}"]

        sn = wb_formula.sheetnames[0]
        ws_f = wb_formula[sn]
        ws_v = wb_value[sn]
        lines.append(f"  Sheet '{sn}': {ws_f.dimensions}")

        for row in ws_v.iter_rows(
            min_row=1, max_row=min(5, ws_v.max_row), values_only=True,
        ):
            lines.append(f"    {list(row)}")

        none_cells: list[str] = []
        for row_f, row_v in zip(
            ws_f.iter_rows(min_row=1, max_row=min(30, ws_f.max_row)),
            ws_v.iter_rows(min_row=1, max_row=min(30, ws_v.max_row)),
        ):
            for cf, cv in zip(row_f, row_v):
                formula_val = cf.value
                cached_val = cv.value
                if (
                    isinstance(formula_val, str)
                    and formula_val.startswith("=")
                    and cached_val is None
                ):
                    none_cells.append(cf.coordinate)

        if none_cells:
            lines.append(
                f"  WARNING: {len(none_cells)} cells have formulas but NO cached "
                f"value -- evaluator will see None: {none_cells[:10]}"
            )
            lines.append(
                "  FIX: Compute values in Python and write literal "
                "numbers/strings instead of formulas."
            )
        else:
            lines.append("  All cells have concrete values. Looks good.")

        wb_formula.close()
        wb_value.close()
        return "\n".join(lines)
    except Exception as e:  # noqa: BLE001
        return f"\n\n[AUTO-VERIFY] Could not inspect output: {e}"


# Command aliases that the ReAct agent may request. Every accepted alias is
# resolved to this process's interpreter before execution, so behavior does not
# depend on PATH and similarly named executables cannot bypass the allow-list.
_PYTHON_ALIASES = {"python", "python3", "python.exe", "python3.exe"}

# ``python - <<'TAG' ... TAG``: there is no shell, so the heredoc body is passed to python's stdin
# here (as a shell would). Without this the script was dropped and the probe printed nothing or
# waited on the inherited stdin until the timeout.
_HEREDOC = re.compile(r"^\s*(\S+)\s+-\s*<<-?\s*(['\"]?)(\w+)\2[ \t]*\n(.*?)\n[ \t]*\3[ \t]*$", re.S)


# ── Bash execution ────────────────────────────────────────────────────────────

def _run_bash(cmd: str, work_dir: str, timeout: int = 60, status: dict | None = None) -> str:
    """``status`` (optional) receives ``kind`` (blocked/timeout/error/ran) and ``returncode``."""
    status = status if status is not None else {}
    stdin_text = ""
    heredoc = _HEREDOC.match(cmd)
    if heredoc:
        cmd, stdin_text = f"{heredoc.group(1)} -", heredoc.group(4) + "\n"
    try:
        parts = shlex.split(cmd, posix=os.name != "nt")
        if os.name == "nt":
            # shlex in non-POSIX mode retains surrounding quotes.
            parts = [
                part[1:-1]
                if len(part) >= 2 and part[0] == part[-1] and part[0] in {'"', "'"}
                else part
                for part in parts
            ]
        if not parts:
            return "[error: empty command]"
        exe_name = parts[0].replace("\\", "/").rsplit("/", 1)[-1].lower()
        if exe_name not in _PYTHON_ALIASES:
            status["kind"] = "blocked"
            return (
                f"[blocked: '{parts[0]}' not in allow-list "
                f"{sorted(_PYTHON_ALIASES)}; "
                "use Python to manipulate spreadsheets]"
            )
        parts[0] = sys.executable
        with tempfile.TemporaryDirectory(
            prefix="skillopt-generated-", ignore_cleanup_errors=True
        ) as temp_dir:
            proc = subprocess.run(
                parts,
                shell=False,
                input=stdin_text,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=work_dir,
                env=generated_code_env(work_dir, temp_dir),
            )
        out = (proc.stdout + proc.stderr).strip()
        status.update(kind="ran", returncode=proc.returncode)
    except subprocess.TimeoutExpired:
        status["kind"] = "timeout"
        return f"[timeout after {timeout}s]"
    except Exception as e:  # noqa: BLE001
        status["kind"] = "error"
        return f"[error: {e}]"
    if len(out) > 4000:
        out = out[:3800] + f"\n...[truncated, {len(out)} total chars]"
    result = out or "(no output)"

    if "solution.py" in cmd and "python" in cmd.lower():
        status["solution_run"] = True
        result += _auto_verify(work_dir)

    return result


def _assistant_tool_calls(message) -> list[dict]:
    tool_calls = getattr(message, "tool_calls", None) or []
    return [
        tool_call.model_dump() if hasattr(tool_call, "model_dump") else dict(tool_call)
        for tool_call in tool_calls
    ]


def _react_loop(
    system: str,
    user: str,
    work_dir: str,
    max_turns: int,
    max_output_tokens: int,
    cost: dict | None = None,
    probe_handler=None,
    pre_write_gate=None,
    post_run_gate=None,
) -> dict:
    """``cost`` (optional) collects LLM usage, solution.py runs as exec runs, and per-kind tool counts.

    ``probe_handler`` (optional) replaces the LLM's workbook inspections: a ``bash`` call that does not
    run solution.py goes to ``probe_handler(cmd, last_solution_output)`` instead of being executed.
    It returns the tool output, or ``None`` to run the command as in the baseline.

    ``pre_write_gate`` (optional) decides, until solution.py is first written, whether the LLM's next
    inspection or write is executed: ``allow("probe"|"write") -> (ok, message)``; ``observe(cmd, out)``
    after each executed inspection and ``wrote_solution()`` after the first solution.py write.

    ``post_run_gate`` (optional) decides when to stop once solution.py has run: ``after_run(output)``
    returns True to end the loop right after that run; ``on_stop()`` returns feedback that replaces the
    LLM's stop (the loop continues), or None to let it stop.
    """
    last_solution_output = ""
    stats = {"react_llm_turns": 0, "react_tool_calls": 0, "react_probe_calls": 0, "react_write_calls": 0,
             "react_solution_runs": 0, "react_blocked_calls": 0, "react_probe_errors": 0,
             "react_first_solution_turn": None, "react_stop": "max_turns"}
    messages: list[dict] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    conversation: list[dict] = []
    n_turns = 0

    for turn in range(max_turns):
        started, usage, failed = time.monotonic(), {}, True
        try:
            message, usage = chat_target_messages(
                messages=messages,
                tools=[BASH_TOOL_CHAT, WRITE_FILE_TOOL_CHAT],
                tool_choice="auto",
                max_completion_tokens=max_output_tokens,
                retries=5,
                stage="rollout",
                return_message=True,
            )
            failed = False
        finally:
            add_llm(cost, usage, time.monotonic() - started, error=failed)
            if cost is not None:
                cost.update(stats)
        stats["react_llm_turns"] += 1

        assistant_text = str(getattr(message, "content", "") or "")
        tool_calls = _assistant_tool_calls(message)
        assistant_payload: dict = {"role": "assistant", "content": assistant_text}
        if tool_calls:
            assistant_payload["tool_calls"] = tool_calls
        messages.append(assistant_payload)

        if not tool_calls:
            conversation.append({"type": "message", "content": assistant_text})
            feedback = post_run_gate.on_stop() if post_run_gate is not None else None
            if feedback:
                stats["react_stop_refused"] = stats.get("react_stop_refused", 0) + 1
                conversation.append({"type": "message", "role": "user", "content": feedback, "gated": True})
                messages.append({"role": "user", "content": feedback})
                continue
            stats["react_stop"] = "no_tool_call"
            break

        accepted = False

        for tool_call in tool_calls:
            n_turns += 1
            stats["react_tool_calls"] += 1
            function = tool_call.get("function", {}) or {}
            try:
                args = json.loads(str(function.get("arguments", "{}") or "{}"))
            except json.JSONDecodeError:
                args = {}

            if function.get("name") == "write_file":
                is_solution = args.get("path", "").endswith("solution.py")
                allowed, refusal = (pre_write_gate.allow("write") if pre_write_gate is not None and is_solution
                                    else (True, ""))
                if not allowed:
                    stats["react_gated_calls"] = stats.get("react_gated_calls", 0) + 1
                    obs = refusal
                    conversation.append({"type": "tool_call", "cmd": f"[write_file] {args.get('path', '')}",
                                         "obs": obs, "gated": True})
                else:
                    stats["react_write_calls"] += 1
                    if is_solution and stats["react_first_solution_turn"] is None:
                        stats["react_first_solution_turn"] = turn + 1
                    obs = _write_file(
                        args.get("path", ""),
                        args.get("content", ""),
                        work_dir,
                    )
                    if is_solution and pre_write_gate is not None:
                        pre_write_gate.wrote_solution()
                    conversation.append({
                        "type": "tool_call",
                        "cmd": f"[write_file] {args.get('path', '')}",
                        "obs": obs,
                    })
            else:
                cmd = args.get("cmd", "")
                status: dict = {}
                obs = None
                if probe_handler is not None and not ("solution.py" in cmd and "python" in cmd.lower()):
                    obs = probe_handler(cmd, last_solution_output)
                    if obs is not None:
                        stats["react_probe_calls"] += 1
                        stats["react_controller_probes"] = stats.get("react_controller_probes", 0) + 1
                        conversation.append({"type": "tool_call", "cmd": cmd, "obs": obs, "controller": True})
                is_solution_run = "solution.py" in cmd and "python" in cmd.lower()
                if obs is None and pre_write_gate is not None and not is_solution_run:
                    action = "write" if pre_write_gate.is_write_command(cmd) else "probe"
                    allowed, refusal = pre_write_gate.allow(action)
                    if not allowed:
                        stats["react_gated_calls"] = stats.get("react_gated_calls", 0) + 1
                        obs = refusal
                        status = {"kind": "gated"}
                        conversation.append({"type": "tool_call", "cmd": cmd, "obs": obs, "gated": True})
                if obs is None:
                    run_started = time.monotonic()
                    obs = _run_bash(cmd, work_dir, status=status)
                    conversation.append({"type": "tool_call", "cmd": cmd, "obs": obs})
                    if (pre_write_gate is not None and not is_solution_run
                            and not pre_write_gate.is_write_command(cmd)):
                        pre_write_gate.observe(cmd, obs)
                ok = status.get("kind") == "ran" and status.get("returncode") == 0
                if not status or status.get("kind") == "gated":
                    pass  # answered by the probe handler or refused by the pre-write gate
                elif status.get("kind") == "blocked":
                    stats["react_blocked_calls"] += 1
                elif status.get("solution_run"):
                    stats["react_solution_runs"] += 1
                    add_exec(cost, ok, time.monotonic() - run_started)
                    last_solution_output = obs
                    if post_run_gate is not None and post_run_gate.after_run(obs):
                        accepted = True
                else:
                    stats["react_probe_calls"] += 1
                    stats["react_probe_errors"] += int(not ok)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.get("id", ""),
                    "content": obs,
                }
            )
            if accepted:
                break

        if accepted:
            stats["react_stop"] = "verified"
            break

    if cost is not None:
        cost.update(stats)
    return {"conversation": conversation, "n_turns": n_turns, **stats}


# ── Public API ────────────────────────────────────────────────────────────────

def run_react(
    instruction: str,
    input_path: str,
    output_path: str,
    work_dir: str,
    instruction_type: str = "",
    answer_position: str = "",
    skill_content: str = "",
    max_turns: int = 30,
    max_output_tokens: int = 16384,
    diagnostic_mode: bool = False,
    diagnostic_instruction: str = "",
    diagnostic_trace_context: str = "",
    cost: dict | None = None,
    probe_handler=None,
    pre_write_gate=None,
    post_run_gate=None,
) -> dict:
    """Run the ReAct agent for one task.

    Returns:
        {
          "conversation": [...],  # list of {type, cmd/content, obs?}
          "n_turns": int,         # number of bash tool calls made
        }
    """
    system = _build_system(skill_content)
    user = _build_user(
        instruction,
        input_path,
        output_path,
        instruction_type,
        answer_position,
        diagnostic_mode=diagnostic_mode,
        diagnostic_instruction=diagnostic_instruction,
        diagnostic_trace_context=diagnostic_trace_context,
    )
    if probe_handler is not None and getattr(probe_handler, "system_note", ""):
        system = f"{system}\n\n{probe_handler.system_note}"
    result = _react_loop(system, user, work_dir, max_turns, max_output_tokens, cost=cost,
                         probe_handler=probe_handler, pre_write_gate=pre_write_gate,
                         post_run_gate=post_run_gate)
    result["target_system_prompt"] = system
    result["target_user_prompt"] = user
    return result
