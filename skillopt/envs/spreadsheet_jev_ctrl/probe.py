"""#6 Information Acquisition Strategy for SpreadsheetBench ReAct runs.

In the ReAct baseline the LLM decides what to look at in the workbook by writing its own inspection
commands. Here that choice is Jev's: whenever the LLM calls ``bash`` for anything other than running
``solution.py``, its command is not executed. Instead Jev picks one inspection from a fixed menu that
code builds from the workbook (all-sheets overview, sheet overview, more rows, last rows, formulas,
column profile, the answer area, workbook structure, and the saved output once it exists), and the
result is returned as the tool output. The LLM still decides when to inspect, writes and runs solution.py, and stops.

Jev sees the task (instruction, instruction type, answer position), the sheet list, every inspection
result returned so far and the latest solution.py run output: what the LLM has seen at that point.
"""
from __future__ import annotations

import os
import re
import time

import openpyxl
from openpyxl.utils.cell import column_index_from_string, coordinate_from_string, get_column_letter

from skillopt.envs.spreadsheet_jev_ctrl.gate import collect_evidence
from skillopt.envs.spreadsheetbench.metrics import _target_cells
from skillopt.model.jev_client import get_answers

_OBS_CHARS = 4000
_HISTORY_CHARS = 2500
_MAX_SHEETS = 6
_MAX_COLS = 15
_SCAN_COLS = 60
_SCAN_ROWS = 5000
# Long enough for whole formulas and typical text cells (40 cut 23% of inspections mid-formula).
_CELL_CHARS = 200
_OVERVIEW_ROWS = 15
_OVERVIEW_COLS = 20
_PAGE_ROWS = 30
# A command that saves a workbook or writes a file is the LLM doing the task, not inspecting: it runs
# as in the baseline (the LLM sometimes edits the workbook directly instead of via solution.py).
_WRITES = re.compile(r"\.save\(|to_excel\(|open\([^)]*['\"][wa]b?['\"]|\.write_text\(|\.write_bytes\(")

SYSTEM_NOTE = (
    "## Workbook inspection\n"
    "A controller inspects the workbook for you. Any `bash` call other than running "
    "`python solution.py` is not executed: it returns the next inspection result chosen by the "
    "controller (an overview of all sheets, sheet overviews, more rows, formulas, column profiles, the answer area, workbook "
    "structure, or your saved output). Call `bash` with a short command whenever you want more "
    "information. Write `solution.py` with `write_file` and run it with `python solution.py` as usual."
)


def _cell(ws, row: int, col: int):
    """Existing cell or None; ``ws.cell()`` would create empty cells and inflate the sheet size."""
    return ws._cells.get((row, col))  # noqa: SLF001 - openpyxl has no public non-creating lookup


def _val(ws, row: int, col: int):
    cell = _cell(ws, row, col)
    return None if cell is None else cell.value


def _fmt(value) -> str:
    text = repr(value) if isinstance(value, str) else str(value)
    return text if len(text) <= _CELL_CHARS else text[:_CELL_CHARS - 3] + "..."


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit - 40] + f"\n...[truncated, {len(text)} chars]"


def _row_line(ws, row: int, cols: list[int]) -> str:
    cells = [f"{get_column_letter(c)}={_fmt(v)}" for c in cols if (v := _val(ws, row, c)) is not None]
    return f"row {row}: " + (" | ".join(cells) if cells else "(empty)")


def _last_row(ws) -> int:
    last = min(ws.max_row or 1, 1048576)
    for row in range(last, max(0, last - _SCAN_ROWS), -1):
        if any(_val(ws, row, c) is not None for c in range(1, min(ws.max_column or 1, _SCAN_COLS) + 1)):
            return row
    return last


class ProbeController:
    """``probe_handler`` for the ReAct loop: one Jev choice per inspection request."""

    system_note = SYSTEM_NOTE

    def __init__(self, client, *, item: dict, work_dir: str, input_name: str, output_name: str,
                 answer_position: str, cost: dict | None):
        self.client, self.item = client, item
        self.input_path = os.path.join(work_dir, input_name)
        self.output_path = os.path.join(work_dir, output_name)
        self.answer_position = answer_position
        self.cost = cost if cost is not None else {}
        self.cost.setdefault("probe_choices", [])
        # The input is read once, before the agent's scripts can touch the copy in the work dir.
        self.wb = openpyxl.load_workbook(self.input_path)
        self.wb_cached = openpyxl.load_workbook(self.input_path, data_only=True)
        try:
            self.targets = _target_cells(answer_position, self.wb.sheetnames[0]) if answer_position else []
        except Exception:  # noqa: BLE001 - malformed ranges: the answer-area view is skipped
            self.targets = []
        answer_sheets = list(dict.fromkeys(s for s, _ in self.targets if s in self.wb.sheetnames))
        self.sheets = (answer_sheets + [s for s in self.wb.sheetnames if s not in answer_sheets])[:_MAX_SHEETS]
        self.used: set[str] = set()
        self.next_row = {name: 11 for name in self.sheets}
        self.history: list[dict] = []

    # ── menu ────────────────────────────────────────────────────────────────

    def options(self) -> dict[str, str]:
        menu: dict[str, str] = {
            "workbook_overview": (f"Overview of all {len(self.wb.sheetnames)} sheets: size and the first "
                                  f"{_OVERVIEW_ROWS} rows of each"),
        }
        if self.targets:
            menu["answer_area"] = (f"The answer area {self.answer_position}: its cells and the cells around them "
                                   "(rows above/below, columns to the left)"
                                   + (", input -> current output" if os.path.exists(self.output_path) else ""))
        for i, name in enumerate(self.sheets, 1):
            ws = self.wb[name]
            size = f"{ws.max_row}x{ws.max_column}"
            start = self.next_row[name]
            menu[f"overview_{i}"] = f"Overview of sheet '{name}' ({size}): size and rows 1-10"
            if start <= ws.max_row:
                menu[f"rows_{i}"] = f"Rows {start}-{start + _PAGE_ROWS - 1} of sheet '{name}'"
            menu[f"tail_{i}"] = f"Last 10 non-empty rows of sheet '{name}'"
            menu[f"formulas_{i}"] = f"Existing formulas in sheet '{name}' with their cached values"
            menu[f"columns_{i}"] = (f"Column profile of sheet '{name}': header, value types, distinct counts, "
                                    "examples per column")
        menu["structure"] = "Workbook structure: sheets, merged cells, defined names, tables, data validation"
        if os.path.exists(self.output_path):
            menu["output_check"] = ("Your saved output in the answer area: empty cells, formulas without values, "
                                    "unchanged cells, sample values")
        return {k: v for k, v in menu.items() if k not in self.used or k.startswith("rows_")}

    # ── inspections ─────────────────────────────────────────────────────────

    def _sheet(self, key: str) -> str:
        return self.sheets[int(key.split("_", 1)[1]) - 1]

    def run(self, key: str) -> str:
        if key == "workbook_overview":
            return self._workbook_overview()
        if key == "answer_area":
            return self._answer_area()
        if key == "structure":
            return self._structure()
        if key == "output_check":
            ev = collect_evidence(self.input_path, self.output_path, self.answer_position)
            lines = [f"{k}: {v}" for k, v in ev.items() if k != "sample"]
            lines += [f"{s['cell']}: input {s['input_value']!r} -> output {s['output_value']!r}"
                      + (" (formula)" if s["output_is_formula"] else "") for s in ev.get("sample", [])[:30]]
            return "\n".join(lines)
        name = self._sheet(key)
        ws = self.wb[name]
        cols = list(range(1, min(ws.max_column or 1, _MAX_COLS) + 1))
        more = f" (columns beyond {get_column_letter(cols[-1])} not shown)" if (ws.max_column or 0) > _MAX_COLS else ""
        if key.startswith("overview_"):
            lines = [f"Sheet '{name}': {ws.max_row} rows x {ws.max_column} columns, dimensions {ws.dimensions}{more}"]
            lines += [_row_line(ws, r, cols) for r in range(1, min(ws.max_row or 1, 10) + 1)]
            return "\n".join(lines)
        if key.startswith("rows_"):
            start = self.next_row[name]
            end = min(ws.max_row or start, start + _PAGE_ROWS - 1)
            self.next_row[name] = end + 1
            return "\n".join([f"Sheet '{name}' rows {start}-{end}{more}"]
                             + [_row_line(ws, r, cols) for r in range(start, end + 1)])
        if key.startswith("tail_"):
            last = _last_row(ws)
            rows, row = [], last
            while row >= 1 and len(rows) < 10:
                if any(_val(ws, row, c) is not None for c in cols):
                    rows.append(row)
                row -= 1
            return "\n".join([f"Sheet '{name}': last non-empty row {last}{more}"]
                             + [_row_line(ws, r, cols) for r in reversed(rows)])
        if key.startswith("formulas_"):
            return self._formulas(name)
        if key.startswith("columns_"):
            return self._columns(name)
        raise KeyError(key)

    def _answer_area(self) -> str:
        out_wb = None
        if os.path.exists(self.output_path):
            try:
                out_wb = openpyxl.load_workbook(self.output_path, data_only=True)
            except Exception:  # noqa: BLE001
                out_wb = None
        by_sheet: dict[str, set[tuple[int, int]]] = {}
        for sheet, name in self.targets:
            letter, row = coordinate_from_string(name)
            by_sheet.setdefault(sheet, set()).add((row, column_index_from_string(letter)))
        lines = []
        for sheet, cells in list(by_sheet.items())[:3]:
            if sheet not in self.wb.sheetnames:
                lines.append(f"Sheet '{sheet}' is not in the input workbook")
                continue
            ws, wso = self.wb[sheet], (out_wb[sheet] if out_wb and sheet in out_wb.sheetnames else None)
            rows, cols = sorted({r for r, _ in cells}), sorted({c for _, c in cells})
            r1, r2, c1, c2 = rows[0], rows[-1], cols[0], cols[-1]
            lines.append(f"Sheet '{sheet}': {len(cells)} answer cells in rows {r1}-{r2}, columns "
                         f"{get_column_letter(c1)}-{get_column_letter(c2)}. Answer cells are marked *; "
                         + ("shown as input -> output." if wso is not None else "shown with their input value."))
            left = list(range(max(1, c1 - 6), c1))
            show_cols = sorted(set(left) | set(cols[:max(1, _MAX_COLS - len(left))]) | {c2 + 1})
            target_rows = rows if len(rows) <= 25 else rows[:20] + rows[-5:]
            show_rows = sorted(set(range(max(1, r1 - 3), r1)) | set(target_rows) | {r2 + 1, r2 + 2})
            for r in show_rows:
                parts = []
                for c in show_cols:
                    value, letter = _val(ws, r, c), get_column_letter(c)
                    if (r, c) in cells:
                        after = f" -> {_fmt(_val(wso, r, c))}" if wso is not None else ""
                        parts.append(f"*{letter}={_fmt(value)}{after}")
                    elif value is not None:
                        parts.append(f"{letter}={_fmt(value)}")
                lines.append(f"row {r}: " + (" | ".join(parts) if parts else "(empty)"))
        if out_wb is not None:
            out_wb.close()
        return "\n".join(lines)

    def _workbook_overview(self) -> str:
        # Each sheet gets an equal share of the output budget so later sheets are not cut off entirely.
        budget = (_OBS_CHARS - 200) // max(1, len(self.sheets))
        parts = []
        for name in self.sheets:
            ws = self.wb[name]
            cols = list(range(1, min(ws.max_column or 1, _OVERVIEW_COLS) + 1))
            more = (f" (columns beyond {get_column_letter(cols[-1])} not shown)"
                    if (ws.max_column or 0) > _OVERVIEW_COLS else "")
            lines = [f"Sheet '{name}': {ws.max_row} rows x {ws.max_column} columns{more}"]
            lines += [_row_line(ws, r, cols) for r in range(1, min(ws.max_row or 1, _OVERVIEW_ROWS) + 1)]
            parts.append(_clip("\n".join(lines), budget))
        if len(self.wb.sheetnames) > len(self.sheets):
            parts.append(f"(+{len(self.wb.sheetnames) - len(self.sheets)} more sheets not shown)")
        return "\n\n".join(parts)

    def _formulas(self, name: str) -> str:
        ws, wc = self.wb[name], self.wb_cached[name]
        found, per_col = [], {}
        for row in ws.iter_rows(max_row=min(ws.max_row or 1, _SCAN_ROWS), max_col=min(ws.max_column or 1, _SCAN_COLS)):
            for cell in row:
                if cell.data_type == "f":
                    per_col[cell.column_letter] = per_col.get(cell.column_letter, 0) + 1
                    if len(found) < 25:
                        found.append(f"{cell.coordinate}: {_fmt(cell.value)} (cached {_fmt(wc[cell.coordinate].value)})")
        if not per_col:
            return f"Sheet '{name}': no formulas in the scanned area"
        counts = ", ".join(f"{c}:{n}" for c, n in sorted(per_col.items(), key=lambda x: column_index_from_string(x[0])))
        return "\n".join([f"Sheet '{name}': {sum(per_col.values())} formulas (per column {counts})"] + found)

    def _columns(self, name: str) -> str:
        ws = self.wb[name]
        n_cols = min(ws.max_column or 1, 20)
        header_row = next((r for r in range(1, min(ws.max_row or 1, 10) + 1)
                           if sum(isinstance(_val(ws, r, c), str) for c in range(1, n_cols + 1)) >= 2), 1)
        last = min(ws.max_row or header_row, header_row + 3000)
        lines = [f"Sheet '{name}': header row {header_row}, data rows {header_row + 1}-{last} scanned"]
        for c in range(1, n_cols + 1):
            kinds, distinct, examples, filled = {}, set(), [], 0
            for r in range(header_row + 1, last + 1):
                cell = _cell(ws, r, c)
                if cell is None or cell.value is None:
                    continue
                filled += 1
                kind = "formula" if cell.data_type == "f" else type(cell.value).__name__
                kinds[kind] = kinds.get(kind, 0) + 1
                if len(distinct) < 1000:
                    distinct.add(str(cell.value))
                if len(examples) < 3 and str(cell.value) not in examples:
                    examples.append(_fmt(cell.value))
            header = _val(ws, header_row, c)
            lines.append(f"{get_column_letter(c)} {_fmt(header)}: {filled} values, types {kinds}, "
                         f"{len(distinct)}{'+' if len(distinct) >= 1000 else ''} distinct, e.g. {', '.join(examples)}")
        return "\n".join(lines)

    def _structure(self) -> str:
        lines = []
        for ws in self.wb.worksheets:
            merged = [str(r) for r in list(ws.merged_cells.ranges)[:10]]
            lines.append(f"Sheet '{ws.title}' ({ws.sheet_state}): {ws.max_row}x{ws.max_column}; "
                         f"merged {len(ws.merged_cells.ranges)} {merged}; tables {list(ws.tables.keys())}; "
                         f"data validations {len(ws.data_validations.dataValidation)}")
        names = list(self.wb.defined_names.keys()) if hasattr(self.wb.defined_names, "keys") else []
        lines.append(f"Defined names: {names[:20]}")
        return "\n".join(lines)

    # ── decision ────────────────────────────────────────────────────────────

    def _state(self, last_solution_output: str) -> dict:
        return {
            "instruction": self.item.get("instruction", ""),
            "instruction_type": self.item.get("instruction_type", ""),
            "answer_position": self.answer_position,
            "sheets": [{"sheet": ws.title, "size": f"{ws.max_row}x{ws.max_column}"} for ws in self.wb.worksheets],
            "inspections_so_far": self.history,
            "latest_solution_run": _clip(last_solution_output, _HISTORY_CHARS) if last_solution_output
                                   else "solution.py has not been run yet",
        }

    def __call__(self, cmd: str, last_solution_output: str = "") -> str | None:
        if _WRITES.search(cmd or ""):
            self.cost["probe_choices"].append({"key": None, "skipped": "writes_file"})
            return None
        menu = self.options()
        record: dict = {"n_options": len(menu)}
        if not menu:
            record["key"] = None
            self.cost["probe_choices"].append(record)
            return "[controller inspection] No further inspections are available."
        started = time.monotonic()
        try:
            raw = self.client.decide(state=self._state(last_solution_output), questions={"next_inspection": {
                "type": "choice",
                "instructions": ("A Python script will carry out the spreadsheet instruction and write the result "
                                 "into answer_position. Information about the workbook is gathered one inspection "
                                 "at a time. Given the task and everything already seen, select the inspection whose "
                                 "result is most useful next for writing a correct script."),
                "criteria": menu,
            }})
            answer = get_answers(raw)["next_inspection"]
            key = answer.get("choice")
            if key not in menu:
                raise ValueError(f"invalid inspection choice: {key!r}")
            usage = raw.get("usage") or {}
            self.cost["jev_input_tokens"] = self.cost.get("jev_input_tokens", 0) + int(usage.get("input_tokens") or 0)
            self.cost["jev_output_tokens"] = self.cost.get("jev_output_tokens", 0) + int(usage.get("output_tokens") or 0)
            record.update(key=key, probability=(answer.get("probabilities") or {}).get(key))
        except Exception as exc:  # noqa: BLE001 - fall back to running the LLM's own command
            record.update(key=None, fallback=f"{type(exc).__name__}: {exc}"[:200])
            self.cost["jev_call_errors"] = self.cost.get("jev_call_errors", 0) + 1
            key = None
        finally:
            self.cost["jev_calls"] = self.cost.get("jev_calls", 0) + 1
            self.cost["jev_latency_s"] = self.cost.get("jev_latency_s", 0.0) + time.monotonic() - started
        self.cost["probe_choices"].append(record)
        if key is None:
            return None
        description = menu[key]
        try:
            result = self.run(key)
        except Exception as exc:  # noqa: BLE001
            result = f"(inspection failed: {type(exc).__name__}: {exc})"
        self.used.add(key)
        self.history.append({"inspection": description, "result": _clip(result, _HISTORY_CHARS)})
        return _clip(f"[controller inspection: {description}]\n{result}", _OBS_CHARS)
