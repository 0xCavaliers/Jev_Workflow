"""Jev decision points for OfficeQA: task interpretation (#3), evidence sufficiency (#7)
and result verification (#8).

The LLM only reports objective features; every decision below is taken by Jev over a fixed
option set. Option names are fixed in code so skill optimization cannot break parsing.
"""
from __future__ import annotations

import ast
import json
import math
import re
import statistics
from decimal import ROUND_HALF_UP, Decimal

from skillopt.model.jev_client import get_answers


TASK_TYPES = {
    "single_lookup": "One value read directly from a single table cell or text span, at most a unit/scale conversion",
    "arithmetic_combination": "A small fixed number of operands combined by difference, sum, ratio, share or percent change",
    "time_series_aggregate": "Sum, average, count or extremum over an enumerated range of months/quarters/years",
    "statistical_transform": "Standard deviation, z-score, regression, correlation, CAGR, log growth, median or forecast",
}
ANSWER_FORMATS = {
    "single_number": "Exactly one numeric value",
    "multiple_values": "Two or more values or a list/bracketed template",
    "text_or_date": "A name, date, month, category or other non-numeric answer",
}
MODIFIERS = {
    "multi_stage_lookup": (
        "Does one lookup determine the period, entity or row used by a second lookup "
        "(e.g. 'in the month when X peaked, what was Y')?"
    ),
    "currency_or_scale_conversion": (
        "Does the question require converting currencies with exchange rates, or converting between "
        "thousands/millions/billions or nominal and real units?"
    ),
    "treasury_financing_roles": (
        "Does the question concern Treasury offerings/auctions/refundings where amounts offered, tendered, "
        "accepted, exchanged or new cash must be distinguished?"
    ),
    "security_quote_basis": (
        "Does the question involve Treasury security price quotations, yields or bid/ask prices whose quote "
        "basis (e.g. 32nds) matters?"
    ),
}

FEATURE_PROMPT = """Extract objective features from the OfficeQA question. Do not solve it and do not
classify the task. Return only <task_features>JSON</task_features> with keys:
{"requested_measures": ["exact measure phrases quoted from the question"],
 "period_phrases": ["exact date/period phrases quoted from the question"],
 "operation_phrases": ["exact phrases describing any computation, e.g. 'change from', 'standard deviation', 'total'"],
 "unit_and_format_phrases": ["exact phrases about units, rounding, decimals or output template"],
 "entities": ["agencies, securities, countries, currencies or programs named"],
 "dependency_phrases": ["phrases where one value selects another lookup, e.g. 'in the year when'"],
 "expected_output_count": "number of values the question asks for, as an integer"}
Quote the question verbatim; use [] when nothing applies."""


def _extract_tagged_json(text: str, tag: str) -> dict:
    starts = list(re.finditer(rf"<{tag}>", text or "", re.I))
    if not starts:
        raise ValueError(f"Missing <{tag}>")
    body = text[starts[-1].end():].lstrip()
    body = re.sub(r"^```(?:json)?\s*", "", body)
    value, _ = json.JSONDecoder().raw_decode(body)
    if not isinstance(value, dict):
        raise ValueError(f"<{tag}> must contain a JSON object")
    return value


def parse_task_features(text: str) -> dict:
    raw = _extract_tagged_json(text, "task_features")
    keys = ("requested_measures", "period_phrases", "operation_phrases", "unit_and_format_phrases",
            "entities", "dependency_phrases")
    features = {k: [str(v) for v in raw.get(k) or [] if str(v).strip()] for k in keys}
    features["expected_output_count"] = str(raw.get("expected_output_count", "")).strip()
    return features


def _probability(answer: dict, key: str) -> float:
    value = float(answer.get(key, 0.0))
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid Jev {key} value: {value}")
    return value


# ── #3 Task Requirement Interpretation ─────────────────────────────────────

def interpret_task(client, question: str, features: dict, *, modifier_threshold: float = 0.5) -> dict:
    questions = {
        "task_type": {
            "type": "choice",
            "instructions": (
                "Select the processing type required to produce the answer, using the question and its quoted "
                "features. Choose by the final operation applied to retrieved values, not by topic."
            ),
            "criteria": TASK_TYPES,
        },
        "answer_format": {
            "type": "choice",
            "instructions": "Select the shape of the final answer the question requests.",
            "criteria": ANSWER_FORMATS,
        },
    }
    for name, instructions in MODIFIERS.items():
        questions[f"modifier_{name}"] = {
            "type": "noul",
            "instructions": instructions,
            "criteria": {"true": "The question explicitly requires this", "false": "Not required"},
        }
    raw = client.decide(state={"question": question, "question_features": features}, questions=questions)
    answers = get_answers(raw)
    task_type = answers["task_type"].get("choice")
    answer_format = answers["answer_format"].get("choice")
    if task_type not in TASK_TYPES:
        raise ValueError(f"Invalid task_type choice: {task_type}")
    if answer_format not in ANSWER_FORMATS:
        raise ValueError(f"Invalid answer_format choice: {answer_format}")
    modifier_probs = {name: _probability(answers[f"modifier_{name}"], "noul") for name in MODIFIERS}
    return {
        "task_type": task_type,
        "task_type_probabilities": answers["task_type"].get("probabilities"),
        "answer_format": answer_format,
        "answer_format_probabilities": answers["answer_format"].get("probabilities"),
        "modifiers": [name for name, p in modifier_probs.items() if p >= modifier_threshold],
        "modifier_probabilities": modifier_probs,
        "raw_response": raw,
    }


def selected_module_names(interpretation: dict | None) -> list[str] | None:
    """Module keys to inject; ``None`` means inject every module (no interpretation)."""
    if not interpretation:
        return None
    return (
        [f"task.{interpretation['task_type']}"]
        + [f"mod.{name}" for name in interpretation["modifiers"]]
        + [f"format.{interpretation['answer_format']}"]
    )


# ── #7 Information Sufficiency ─────────────────────────────────────────────

LEDGER_PROTOCOL = """## Evidence Ledger Protocol
Use glob/read/grep to collect evidence. When you believe you have the operands, stop calling tools and
return only <evidence_state>JSON</evidence_state>:
{"requirements": [{"id": "R1", "measure": "exact metric and role", "period": "required period/entity",
  "period_basis": "calendar|fiscal|monthly|end-of-period|other", "unit": "required unit"}],
 "observations": [{"requirement_id": "R1", "value": "value as printed", "unit": "source unit",
  "period": "period as printed", "table_title": "...", "row_label": "...", "column_header": "...",
  "source": "file and line/page", "quote": "verbatim source line(s)"}],
 "open_issues": ["continuation pages, conflicting values or anything still unresolved"],
 "formula": "intended operation in words, without calculating"}
List one requirement per operand or period the answer needs, including intermediate lookup keys.
Report facts only: never invent values and do not state whether the evidence is sufficient. The
controller judges sufficiency and tells you whether to retrieve more or to compute."""


def parse_ledger(text: str) -> dict:
    raw = _extract_tagged_json(text, "evidence_state")
    requirements = [r for r in raw.get("requirements") or [] if isinstance(r, dict)]
    observations = [o for o in raw.get("observations") or [] if isinstance(o, dict)]
    if not requirements:
        raise ValueError("evidence_state has no requirements")
    for index, row in enumerate(requirements, start=1):
        row["id"] = str(row.get("id") or f"R{index}")
    # Whitelist fields so no model-written sufficiency verdict reaches Jev.
    return {
        "requirements": requirements,
        "observations": observations,
        "open_issues": [str(x) for x in raw.get("open_issues") or [] if str(x).strip()],
        "formula": str(raw.get("formula") or ""),
    }


def ledger_coverage(ledger: dict) -> dict:
    """Deterministic part of #7: which requirements have a quoted observation with a value."""
    covered = {
        str(o.get("requirement_id"))
        for o in ledger["observations"]
        if str(o.get("value", "")).strip() and str(o.get("quote", "")).strip()
    }
    ids = [r["id"] for r in ledger["requirements"]]
    missing = [rid for rid in ids if rid not in covered]
    return {"score": (len(ids) - len(missing)) / len(ids), "missing_requirement_ids": missing}


def judge_sufficiency(client, *, question: str, interpretation: dict | None, ledger: dict,
                      source_evidence: list[dict], threshold: float) -> dict:
    coverage = ledger_coverage(ledger)
    if coverage["missing_requirement_ids"]:
        # No Jev call needed: an uncovered operand is insufficient by construction.
        return {"sufficient": False, "coverage": coverage, "probability": None, "raw_response": None}
    state = {
        "question": question,
        "task_type": (interpretation or {}).get("task_type"),
        "evidence_ledger": ledger,
        "retrieved_source_evidence": source_evidence,
    }
    raw = client.decide(state=state, questions={
        "evidence_aligned": {
            "type": "noul",
            "instructions": (
                "Is every requirement backed by an observation whose quote appears in "
                "retrieved_source_evidence and whose table title, row label, column header, period, "
                "period basis (calendar vs fiscal), unit and transaction role match what the question asks? "
                "Reject proxies, adjacent rows/columns, estimates where actual values are required, fiscal "
                "rows used for calendar questions, partial time ranges, and unresolved open_issues. "
                "Do not calculate."
            ),
            "criteria": {
                "true": "All operands are present, sourced and semantically aligned with the question",
                "false": "Some operand is misaligned, unsourced, partial, conflicting or a proxy",
            },
        },
    })
    probability = _probability(get_answers(raw)["evidence_aligned"], "noul")
    return {"sufficient": probability >= threshold, "coverage": coverage, "probability": probability,
            "threshold": threshold, "raw_response": raw}


def sufficiency_feedback(decision: dict) -> str:
    missing = decision["coverage"]["missing_requirement_ids"]
    if missing:
        return (
            "Evidence insufficient: no quoted observation yet for requirement(s) "
            + ", ".join(missing)
            + ". Retrieve them (continuation pages, adjacent issues or the matching table), then submit "
            "an updated full <evidence_state>."
        )
    return (
        "Evidence insufficient: at least one observation does not align with the question. Re-check table "
        "title, row label, column header, calendar vs fiscal basis, unit and transaction role against the "
        "source text, retrieve the correct values, then submit an updated full <evidence_state>."
    )


def cap_source_evidence(source_evidence: list[dict], ledger: dict | None, *, max_chars: int = 30000,
                        oracle_chars: int = 12000, item_chars: int = 3000) -> list[dict]:
    """Bound the Jev payload: oracle head plus tool observations that contain ledger values first."""
    if not source_evidence:
        return []
    oracle, tools = source_evidence[0], [e for e in source_evidence[1:] if not is_empty_observation(e["text"])]
    values = {
        re.sub(r"[,$%\s]", "", str(o.get("value", "")))
        for o in (ledger or {}).get("observations", [])
    } - {""}

    def cited(entry):
        compact = re.sub(r"[,$%\s]", "", entry["text"])
        return any(v in compact for v in values)

    ordered = [e for e in reversed(tools) if cited(e)] + [e for e in reversed(tools) if not cited(e)]
    capped = [{"source": oracle["source"], "text": oracle["text"][:oracle_chars]}]
    budget = max_chars - len(capped[0]["text"])
    for entry in ordered:
        if budget <= 0:
            break
        text = entry["text"][:min(item_chars, budget)]
        capped.append({"source": entry["source"], "text": text})
        budget -= len(text)
    return capped


def is_empty_observation(text: str) -> bool:
    head = (text or "").strip()[:40].lower()
    return head.startswith("[no matches]") or (head.startswith("[") and "error" in head)


def ledger_summary(ledger: dict | None) -> dict | None:
    """Ledger without long quotes, for strategy decisions."""
    if not ledger:
        return None
    keys = ("requirement_id", "value", "unit", "period", "table_title", "row_label", "column_header", "source")
    return {
        "requirements": ledger["requirements"],
        "observations": [{k: o.get(k, "") for k in keys} for o in ledger["observations"]],
        "open_issues": ledger["open_issues"],
    }


# ── #6 Information Acquisition Strategy ────────────────────────────────────

ACQUISITION_STRATEGIES = {
    "locate_source_table": "The table or section that reports the requested measure has not been found yet",
    "fetch_missing_periods": "The right table is known but some requested periods/rows are missing "
                             "(continuation page, adjacent issue, earlier/later year block)",
    "verify_table_context": "Values exist but their table title, column header, units, footnotes or "
                            "calendar/fiscal basis are unconfirmed or mismatched",
    "resolve_dependency_key": "A first-stage lookup that selects the period/entity for the main lookup "
                              "is missing or unconfirmed",
    "reconcile_conflicts": "Different sources/issues give conflicting or revised values for the same operand",
}


def choose_acquisition(client, *, question: str, interpretation: dict | None, ledger: dict | None,
                       rejection: dict, tool_history: list[dict]) -> dict:
    state = {
        "question": question,
        "task_type": (interpretation or {}).get("task_type"),
        "modifiers": (interpretation or {}).get("modifiers"),
        "evidence_ledger": ledger_summary(ledger),
        "rejection": {
            "missing_requirement_ids": rejection["coverage"]["missing_requirement_ids"],
            "alignment_probability": rejection.get("probability"),
        },
        "recent_tool_calls": tool_history[-10:],
    }
    raw = client.decide(state=state, questions={
        "next_information": {
            "type": "choice",
            "instructions": (
                "The evidence ledger was rejected. Select which kind of information the agent should acquire "
                "next to close the most important gap. Choose by what is missing or unverified, not by which "
                "tool to use."
            ),
            "criteria": ACQUISITION_STRATEGIES,
        },
    })
    answer = get_answers(raw)["next_information"]
    choice = answer.get("choice")
    if choice not in ACQUISITION_STRATEGIES:
        raise ValueError(f"Invalid acquisition choice: {choice}")
    return {"strategy": choice, "probabilities": answer.get("probabilities"), "raw_response": raw}


# ── #9 Failure Recovery ────────────────────────────────────────────────────

RECOVERY_ACTIONS = {
    "rephrase_search": "Searches miss because patterns are too long or worded differently from the source; "
                       "use shorter literal fragments",
    "switch_source_file": "The current file does not contain the evidence; move to another candidate file or "
                          "an adjacent/later issue",
    "widen_read_window": "Matches were found but the surrounding table/header was never read; read wider "
                         "windows around known line numbers",
    "revise_requirements": "Repeated rejections suggest the requirement list itself (measure, basis, periods) "
                           "is misinterpreted",
    "finalize_best_effort": "Further retrieval is unlikely to help within the remaining budget; stop and compute",
}


def detect_failure(tool_history: list[dict], *, since: int, empty_streak: int = 3,
                   max_repeats: int = 2) -> str | None:
    """Deterministic trigger for #9 over tool calls made after index ``since``."""
    recent = tool_history[since:]
    streak = 0
    for call in reversed(recent):
        if not call["empty"]:
            break
        streak += 1
    if streak >= empty_streak:
        return f"{streak}_consecutive_empty_tool_results"
    seen = [call["cmd"] for call in tool_history[:since]]
    repeats = 0
    for call in recent:
        repeats += call["cmd"] in seen
        seen.append(call["cmd"])
    if repeats >= max_repeats:
        return f"{repeats}_repeated_tool_calls"
    return None


def available_recovery_actions(*, n_candidate_files: int, termination_enabled: bool) -> list[str]:
    """Drop actions that cannot apply: no second file to switch to, or stopping owned by #10."""
    actions = list(RECOVERY_ACTIONS)
    if n_candidate_files <= 1:
        actions.remove("switch_source_file")
    if termination_enabled:
        actions.remove("finalize_best_effort")
    return actions


def choose_recovery(client, *, question: str, interpretation: dict | None, ledger: dict | None,
                    trigger: str, tool_history: list[dict], turns_left: int, candidate_files: list[str],
                    actions: list[str] | None = None) -> dict:
    criteria = {k: v for k, v in RECOVERY_ACTIONS.items() if actions is None or k in actions}
    state = {
        "question": question,
        "task_type": (interpretation or {}).get("task_type"),
        "failure_trigger": trigger,
        "recent_tool_calls": tool_history[-10:],
        "candidate_files": candidate_files[:20],
        "evidence_ledger": ledger_summary(ledger),
        "model_rounds_left": turns_left,
    }
    raw = client.decide(state=state, questions={
        "recovery_action": {
            "type": "choice",
            "instructions": (
                "Retrieval is failing. Select how the agent should recover. grep is a literal, "
                "case-insensitive substring search over one file; read returns a line window."
            ),
            "criteria": criteria,
        },
    })
    answer = get_answers(raw)["recovery_action"]
    choice = answer.get("choice")
    if choice not in criteria:
        raise ValueError(f"Invalid recovery choice: {choice}")
    return {"action": choice, "trigger": trigger, "probabilities": answer.get("probabilities"),
            "raw_response": raw}


# ── #10 Termination / Escalation ───────────────────────────────────────────

TERMINATION_ACTIONS = {
    "continue_retrieval": "The remaining gap looks closable: coverage or alignment is improving, or an "
                          "untried acquisition/recovery remains, and enough rounds are left",
    "finalize_best_effort": "Further retrieval is unlikely to help: the same gap persists across checks, "
                            "retrieval keeps returning nothing new, or too few rounds remain",
}


def choose_termination(client, *, question: str, interpretation: dict | None, ledger: dict | None,
                       check_history: list[dict], tool_history: list[dict], acquisitions: list[str],
                       recoveries: list[str], turns_left: int) -> dict:
    recent = tool_history[-10:]
    state = {
        "question": question,
        "task_type": (interpretation or {}).get("task_type"),
        "evidence_ledger": ledger_summary(ledger),
        "sufficiency_history": check_history,
        "recent_tool_calls": recent,
        "recent_empty_tool_rate": (sum(c["empty"] for c in recent) / len(recent)) if recent else None,
        "acquisition_strategies_tried": acquisitions,
        "recovery_actions_tried": recoveries,
        "model_rounds_left": turns_left,
    }
    raw = client.decide(state=state, questions={
        "termination": {
            "type": "choice",
            "instructions": (
                "The evidence ledger was just rejected. Decide whether the agent should keep retrieving or "
                "stop and compute a best-effort answer from the evidence it has. An answer is always "
                "produced; stopping early only saves rounds when further retrieval is unlikely to change it. "
                "Judge by the trend across sufficiency checks, not by a single check."
            ),
            "criteria": TERMINATION_ACTIONS,
        },
    })
    answer = get_answers(raw)["termination"]
    choice = answer.get("choice")
    if choice not in TERMINATION_ACTIONS:
        raise ValueError(f"Invalid termination choice: {choice}")
    return {"action": choice, "probabilities": answer.get("probabilities"), "raw_response": raw}


# ── #8 Result Verification ─────────────────────────────────────────────────

COMPUTATION_FORMAT = """When you give the final answer, return <computation>JSON</computation> followed by
<answer>...</answer>, where the JSON is:
{"formula": "one arithmetic expression over the operand ids only, e.g. (R2 - R1) / R1 * 100; allowed: + - * / ** ( ) and ln, exp, sqrt, abs, sum, mean, median, stdev (sample), pstdev (population) over [R1, R2, ...]; no prose",
 "operand_values": {"R1": "value after unit conversion", "...": "..."},
 "conversions": "unit/scale/currency/quote-basis conversions applied, or none",
 "steps": "arithmetic steps",
 "unrounded_result": "result before final rounding",
 "final_answer": "the exact string placed in <answer>"}"""

APPROVAL_MESSAGE = "Evidence approved. Compute using only the approved ledger and do not call tools."


_NUMBER_RE = re.compile(r"\(?-?\$?\d[\d,]*(?:\.\d+)?\)?|\(?-?\$?\.\d+\)?")
_WORD_DECIMALS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
_SAFE_FUNCS = {
    "ln": math.log, "log": math.log, "log10": math.log10, "exp": math.exp, "sqrt": math.sqrt,
    "abs": abs, "min": min, "max": max, "round": round,
    "sum": lambda *a: sum(_flatten(a)),
    "mean": lambda *a: statistics.mean(_flatten(a)),
    "average": lambda *a: statistics.mean(_flatten(a)),
    "median": lambda *a: statistics.median(_flatten(a)),
    "stdev": lambda *a: statistics.stdev(_flatten(a)),
    "pstdev": lambda *a: statistics.pstdev(_flatten(a)),
}


def _flatten(args) -> list[float]:
    out: list[float] = []
    for value in args:
        if isinstance(value, (list, tuple)):
            out.extend(_flatten(value))
        else:
            out.append(value)
    return out


def parse_number(text) -> float | None:
    """Parse a printed value such as '2,602', '$1.5', '12.3%', '(45)' or '-0.8'."""
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return float(text)
    match = _NUMBER_RE.search(str(text or ""))
    if not match:
        return None
    token = match.group(0)
    negative = token.startswith("(") and token.endswith(")")
    cleaned = token.strip("()").replace("$", "").replace(",", "")
    try:
        value = float(cleaned)
    except ValueError:
        return None
    return -abs(value) if negative else value


def _decimals(text: str) -> int:
    match = _NUMBER_RE.search(str(text or ""))
    if not match or "." not in match.group(0):
        return 0
    return len(match.group(0).split(".", 1)[1].rstrip(")"))


def requested_decimals(question: str) -> int | None:
    q = question.lower()
    match = re.search(r"\b(\d+|one|two|three|four|five)\s+decimal(?:\s+place)?s?\b", q)
    if match:
        word = match.group(1)
        return int(word) if word.isdigit() else _WORD_DECIMALS[word]
    for phrase, places in (("thousandth", 3), ("hundredth", 2), ("tenth", 1)):
        if f"nearest {phrase}" in q:
            return places
    if re.search(r"nearest (?:whole|integer|dollar|million|billion|thousand)|whole number|round(?:ed)? to (?:an|the nearest) integer", q):
        return 0
    return None


def _safe_eval(node, names: dict[str, float]):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body, names)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id not in names:
            raise ValueError(f"unknown name {node.id}")
        return names[node.id]
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_safe_eval(e, names) for e in node.elts]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _safe_eval(node.operand, names)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        left, right = _safe_eval(node.left, names), _safe_eval(node.right, names)
        ops = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
               ast.Div: lambda a, b: a / b, ast.Pow: lambda a, b: a ** b}
        if type(node.op) not in ops:
            raise ValueError("unsupported operator")
        return ops[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id.lower() in _SAFE_FUNCS:
        return _SAFE_FUNCS[node.func.id.lower()](*[_safe_eval(a, names) for a in node.args])
    raise ValueError(f"unsupported expression: {type(node).__name__}")


def recheck_computation(question: str, computation: dict, final_answer: str, *,
                        rel_tol: float = 1e-6) -> dict:
    """Deterministic part of #8: re-evaluate the stated formula and check final rounding.

    Returns status 'ok', 'mismatch', or 'skipped' (formula/operands not machine-evaluable).
    Only arithmetic and rounding are checked; whether the formula is the right one stays with Jev.
    """
    formula = str(computation.get("formula") or "")
    operands = computation.get("operand_values")
    if not formula or not isinstance(operands, dict) or not operands:
        return {"status": "skipped", "reason": "missing formula or operand_values"}
    names: dict[str, float] = {}
    for key, raw in operands.items():
        value = parse_number(raw)
        if value is None or not re.fullmatch(r"[A-Za-z_]\w*", str(key)):
            return {"status": "skipped", "reason": f"unparseable operand {key}"}
        names[str(key)] = value
    expr = re.split(r"=|,\s*where\b|;", formula, maxsplit=1)[0]
    expr = re.sub(r"\|([^|]+)\|", r"abs(\1)", expr)
    expr = (expr.replace("×", "*").replace("·", "*").replace("÷", "/").replace("−", "-")
            .replace("^", "**").replace("%", ""))
    try:
        recomputed = float(_safe_eval(ast.parse(expr.strip(), mode="eval"), names))
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError, statistics.StatisticsError) as exc:
        return {"status": "skipped", "reason": f"formula not evaluable: {exc}"}
    if not math.isfinite(recomputed):
        return {"status": "skipped", "reason": "non-finite result"}
    answer_value = parse_number(final_answer)
    if answer_value is None:
        return {"status": "skipped", "reason": "non-numeric final answer", "recomputed": recomputed}

    want = requested_decimals(question)
    got = _decimals(final_answer)
    places = want if want is not None else got
    # Half-up on the shortest repr, so 90.815 rounds to 90.82 as a person would.
    expected = float(Decimal(repr(recomputed)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))
    problems = []
    if want is not None and got != want:
        problems.append(f"the question asks for {want} decimal place(s) but the answer has {got}")
    if not math.isclose(answer_value, expected, rel_tol=rel_tol, abs_tol=0.5 * 10 ** -places + 1e-12):
        problems.append(
            f"evaluating your formula on your operand values gives {recomputed:.10g}, which rounds to "
            f"{expected:.{places}f}, but your answer is {final_answer.strip()}"
        )
    return {"status": "mismatch" if problems else "ok", "recomputed": recomputed,
            "expected_rounded": f"{expected:.{places}f}", "requested_decimals": want, "problems": problems}


def recheck_feedback(result: dict) -> str:
    return (
        "Code recheck failed: " + "; ".join(result["problems"]) + ". Do not round intermediate values. "
        "If the formula or operands themselves are wrong, fix them; otherwise use the recomputed value. "
        "Return an updated <computation> and <answer>."
    )


def parse_computation(text: str) -> dict:
    raw = _extract_tagged_json(text, "computation")
    keys = ("formula", "operand_values", "conversions", "steps", "unrounded_result", "final_answer")
    return {k: raw.get(k, "") for k in keys}


def verify_result(client, *, question: str, interpretation: dict | None, ledger: dict | None,
                  computation: dict, final_answer: str, threshold: float) -> dict:
    state = {
        "question": question,
        "task_type": (interpretation or {}).get("task_type"),
        "answer_format": (interpretation or {}).get("answer_format"),
        "evidence_ledger": ledger,
        "computation": computation,
        "final_answer": final_answer,
    }
    raw = client.decide(state=state, questions={
        "computation_conforms": {
            "type": "noul",
            "instructions": (
                "Does the computation apply the operation the question asks for to the ledger values? Check "
                "operand selection, direction/sign of differences, denominators of shares and percent "
                "changes, inclusive endpoints and observation count, sample vs population conventions, "
                "log vs simple growth, unit/currency/32nds conversions, and that no intermediate value was "
                "rounded early."
            ),
            "criteria": {"true": "Operation, operands and conventions match the question",
                         "false": "Wrong operation, operand, direction, convention or conversion"},
        },
        "format_conforms": {
            "type": "noul",
            "instructions": (
                "Does final_answer equal the computation's result expressed in the unit, scale, precision "
                "and template the question requests, without extra unit words or explanatory text?"
            ),
            "criteria": {"true": "Exactly the requested unit, precision and template",
                         "false": "Wrong unit/scale, precision, template, or extra text"},
        },
    })
    answers = get_answers(raw)
    computation_p = _probability(answers["computation_conforms"], "noul")
    format_p = _probability(answers["format_conforms"], "noul")
    return {
        "computation_probability": computation_p,
        "format_probability": format_p,
        "threshold": threshold,
        "computation_ok": computation_p >= threshold,
        "format_ok": format_p >= threshold,
        "accepted": computation_p >= threshold and format_p >= threshold,
        "raw_response": raw,
    }


def verification_feedback(decision: dict) -> str:
    problems = []
    if not decision["computation_ok"]:
        problems.append(
            "the computation may not match the requested operation (re-check operands, direction, "
            "denominator, endpoints, statistical convention and conversions)"
        )
    if not decision["format_ok"]:
        problems.append(
            "the final answer may not match the requested unit, precision or template"
        )
    return (
        "Verification failed: " + "; ".join(problems) + ". Recompute from the approved ledger and return an "
        "updated <computation> and <answer>."
    )
