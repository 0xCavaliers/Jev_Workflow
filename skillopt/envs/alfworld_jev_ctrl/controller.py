"""Jev replacement of single ALFWorld decision points.

Each point moves one decision the baseline model makes inside its own reasoning to Jev. The model
signals the decision with an empty marker instead of an action (trigger mode 1: the model signals;
anything it writes inside the marker is ignored). Jev then chooses among the environment's own
admissible actions and that action is executed as is.

- #6 Information Acquisition Strategy (``<search_request/>``): where to go next while the agent's hands
  are empty. Options: admissible ``go to X`` / ``open X``. A ``go to`` / ``open`` the model outputs directly
  while empty-handed counts as the same signal (its chosen target is not passed on), so every such
  decision goes through Jev.
- #7 Information Sufficiency (``<pickup_request/>``): whether a visible object is the one the task
  needs. Options: admissible ``take X from Y`` plus ``none``; on ``none`` the model is asked again for a
  different action and keeps every other decision, including where to search next. A ``take`` action
  the model outputs directly counts as the same signal, so every pickup goes through Jev; the model's
  chosen object is not passed on. After ``none`` a take from the model is not executed (``look`` instead).

- #2 Plan / Replan Decision (no marker): while the agent holds an object, what to do next. Every such
  step belongs to Jev, which picks from the full admissible action list; the model is not called. The
  step is detected from the environment's own pickup/place messages in the raw history, so the model
  cannot bypass it. If Jev fails on such a step, the model decides it and it counts as a fallback.

- #9 Failure Recovery (no marker): the step right after an action failed, i.e. the environment replied
  "Nothing happens.". That step belongs to Jev, which picks from the full admissible action list; the
  model is not called. The trigger is the environment's own reply, so the model cannot bypass it. When
  #2 is also enabled, #9 takes precedence on a holding step that follows a failure.

- #3 Task Requirement Interpretation (once per episode): which task type this is. Jev chooses among the
  six ALFWorld task types from the task description and the initial room description only (never the
  game file name, which encodes the answer). The model keeps its full skill; every prompt of the episode
  gets a short note naming the type and quoting that type's entries from the skill's own Task Types
  table. If Jev fails, no note is added (baseline behavior).

Jev's input contains no model-written content: the task, the rules for that decision moved out of the
model's skill, the current observation, the options, and either the raw episode transcript
(``jev_history: full``, default) or exactly the model's own step view (``recent2``). If Jev fails, the
model makes the decision instead and the step is counted as a fallback.
"""
from __future__ import annotations

import re
import time

from skillopt.model import chat_target
from skillopt.model.jev_client import get_answers

_SYSTEM = "You are an expert agent operating in the ALFRED Embodied Environment."
JEV_HISTORY_MODES = ("full", "recent2")
# Bound the Jev payload; a 50-step episode transcript is ~6k characters.
_MAX_HISTORY_CHARS = 30000
_ADMISSIBLE_RE = re.compile(r"admissible actions of the current situation are:\s*\[(.*?)\]\.", re.S)
_OBSERVATION_RE = re.compile(r"current observation is:(.*?)Your admissible actions", re.S)
_NONE_KEY = "none"
_PICK_RE = re.compile(r"\byou pick up the ([\w ]+?) from the", re.I)
_PLACE_RE = re.compile(r"\byou (?:move|put) the ([\w ]+?) (?:to|in|on|into|onto) the", re.I)
_ACTION_RE = re.compile(r"<action>(.*?)</action>", re.S)
_NONE_FALLBACK_ACTION = "<think>[controller] Jev chose to take nothing here</think><action>look</action>"

SEARCH_PROTOCOL = """## Search Decision Protocol (controller)
Deciding WHERE to go is done by the controller whenever your hands are empty, not by you.
Whenever your hands are empty and you would otherwise go somewhere or open something (to look for an
object or tool, or to visit an appliance or the destination), do not choose the location. Output only:
<think>...</think>
<search_request/>
The controller then executes the next move itself.
In every other situation (taking a visible object; cleaning, heating, cooling or using; acting while
holding an object) output <think>...</think> then <action>...</action> as usual."""

HOLD_PROTOCOL = """## Holding Phase (controller)
While you are holding an object, the controller chooses every action (going to an appliance or the
destination, cleaning/heating/cooling/using, moving or placing). You will only be asked to act when your
hands are empty."""

FAIL_PROTOCOL = """## After a Failed Action (controller)
When the environment answers "Nothing happens." to your action, the controller chooses the next action.
You continue on the step after that."""

FAIL_FALLBACK = """## Controller Decision
No controller decision is available for this step. Your last action had no effect ("Nothing happens.");
choose the next action yourself. Output <think>...</think> then <action>...</action>."""

HOLD_FALLBACK = """## Controller Decision
No controller decision is available for this step. You are holding an object; choose the next action
yourself. Output <think>...</think> then <action>...</action>."""

PICKUP_PROTOCOL = """## Pickup Decision Protocol (controller)
Deciding WHICH visible object to pick up, and whether to pick one up here at all, is done by the
controller, not by you. Whenever you would otherwise output a `take ... from ...` action, do not
choose the object. Output only:
<think>...</think>
<pickup_request/>
The controller then either executes the pickup itself or tells you that nothing here should be taken.
In every other situation output <think>...</think> then <action>...</action> as usual."""


def _guidance_markers(name: str) -> tuple[str, str]:
    return f"<!-- JEV_{name}_GUIDANCE_START -->", f"<!-- JEV_{name}_GUIDANCE_END -->"


def split_guidance(skill_content: str, name: str) -> tuple[str, str]:
    """Return (skill for the model, guidance block ``name`` for Jev)."""
    start_marker, end_marker = _guidance_markers(name)
    start, end = skill_content.find(start_marker), skill_content.find(end_marker)
    if start == -1 or end == -1 or end < start:
        return skill_content, ""
    guidance = skill_content[start + len(start_marker):end].strip()
    model_skill = (skill_content[:start].rstrip() + "\n" + skill_content[end + len(end_marker):].lstrip()).strip()
    return model_skill + "\n", guidance


def split_search_guidance(skill_content: str) -> tuple[str, str]:
    return split_guidance(skill_content, "SEARCH")


def format_episode_history(initial_observation: str, history: list[dict]) -> str:
    """Raw transcript: the initial observation, then every executed action and its feedback."""
    lines = [f"[start] {initial_observation.strip()}"] if initial_observation.strip() else []
    for step in history:
        lines.append(f"[step {int(step.get('step', 0)) + 1}] > {step.get('action') or ''}\n"
                     f"{str(step.get('env_feedback') or '').strip()}")
    text = "\n".join(lines)
    if len(text) > _MAX_HISTORY_CHARS:
        # Keep the room description and the most recent steps.
        head = lines[0] if lines and lines[0].startswith("[start]") else ""
        text = head + "\n[... earlier steps omitted ...]\n" + text[-(_MAX_HISTORY_CHARS - len(head)):]
    return text


def admissible_actions(prompt: str) -> list[str]:
    match = _ADMISSIBLE_RE.search(prompt or "")
    if not match:
        return []
    return [a.strip().strip("'") for a in match.group(1).split("\n") if a.strip().strip("'")]


def _option_key(action: str) -> str:
    return re.sub(r"\W+", "_", action).strip("_")


def search_options(actions: list[str]) -> dict[str, str]:
    """#6 option key -> admissible ``go to`` / ``open`` action."""
    return {_option_key(a): a for a in actions if re.match(r"^(?:go to|open) \S", a)}


def pickup_options(actions: list[str]) -> dict[str, str]:
    """#7 option key -> admissible ``take X from Y`` action."""
    return {_option_key(a): a for a in actions if re.match(r"^take \S.* from \S", a)}


class _DecisionPoint:
    """One decision point: marker, option set, Jev question and what to do with each answer."""

    point: int
    name: str
    marker: re.Pattern
    question_key: str
    guidance_name: str
    guidance_state_key: str
    instructions: str
    fallback_message: str

    def options(self, actions: list[str]) -> dict[str, str]:
        raise NotImplementedError

    def criteria(self, options: dict[str, str]) -> dict[str, str]:
        return dict(options)

    def resolve(self, key: str, options: dict[str, str]) -> str | None:
        """Admissible action to execute, or None when the model should act instead."""
        return options[key]

    def none_message(self) -> str:
        return self.fallback_message

    def signal(self, response: str, options_for, history=None) -> str | None:
        """'marker' when the model emitted the marker, 'direct' for a direct action of this kind."""
        return "marker" if self.marker.search(response or "") else None

    def violates_none(self, response: str) -> bool:
        """After Jev chose none, would executing this model response override that decision?"""
        return False


class _SearchPoint(_DecisionPoint):
    # Payload kept identical to the #6 v2 full run (outputs/eval_alfworld_jev_ctrl_..._20261014_181610).
    point = 6
    name = "search"
    marker = re.compile(r"<search_request\b", re.I)
    question_key = "search_action"
    guidance_name = "SEARCH"
    guidance_state_key = "search_guidance"
    instructions = (
        "The agent needs an object (or a tool such as a desklamp) for the task that it is not holding "
        "and cannot see. Select the next action to look for it. Use episode_history (or agent_view) to "
        "tell which receptacles were already visited or opened and what they contained, and follow "
        "search_guidance."
    )
    fallback_message = """## Controller Decision
No controller decision is available for this step. Choose the next place to search yourself.
Do not output <search_request/>. Output <think>...</think> then <action>...</action>."""

    def options(self, actions):
        return search_options(actions)

    def signal(self, response, options_for, history=None):
        if self.marker.search(response or ""):
            return "marker"
        action = _ACTION_RE.search(response or "")
        # A move while empty-handed is this decision point however the model phrases it; moves while
        # holding an object belong to #2. Only when the move is admissible, as in the baseline otherwise.
        if (action and re.match(r"^(?:go to|open) \S", action.group(1).strip().lower())
                and held_object(history or []) is None and options_for()):
            return "direct"
        return None


class _PickupPoint(_DecisionPoint):
    point = 7
    name = "pickup"
    marker = re.compile(r"<pickup_request\b", re.I)
    question_key = "pickup_action"
    guidance_name = "PICKUP"
    guidance_state_key = "pickup_guidance"
    instructions = (
        "The agent is about to pick up a visible object. Decide whether one of the visible objects is "
        "exactly an object the task still needs, and if so which one to take. Choose none when no visible "
        "object is exactly the requested type, or when the needed objects are already handled. Use "
        "episode_history (or agent_view) to know what the agent already holds, picked up or placed, and "
        "follow pickup_guidance."
    )
    fallback_message = """## Controller Decision
No controller decision is available for this step. Decide yourself which object, if any, to take.
Do not output <pickup_request/>. Output <think>...</think> then <action>...</action>."""

    def options(self, actions):
        return pickup_options(actions)

    def criteria(self, options):
        return {**options, _NONE_KEY: "Take nothing here: no visible object is one the task still needs"}

    def resolve(self, key, options):
        return None if key == _NONE_KEY else options[key]

    def signal(self, response, options_for, history=None):
        if self.marker.search(response or ""):
            return "marker"
        action = _ACTION_RE.search(response or "")
        # Only when the take is actually admissible; otherwise the step behaves as in the baseline.
        if action and re.match(r"^take \S", action.group(1).strip().lower()) and options_for():
            return "direct"
        return None

    def violates_none(self, response):
        action = _ACTION_RE.search(response or "")
        return bool(action and re.match(r"^take \S", action.group(1).strip().lower()))

    def none_message(self):
        return """## Controller Decision
None of the visible objects here should be taken for this task. Do not take anything here.
Choose a different admissible action. Do not output <pickup_request/>.
Output <think>...</think> then <action>...</action>."""


def held_object(history: list[dict]) -> str | None:
    """Object the agent holds after ``history``, read from the environment's own messages."""
    held = None
    for step in history:
        feedback = str(step.get("env_feedback") or "")
        picked = _PICK_RE.search(feedback)
        if picked:
            held = picked.group(1).strip()
        elif _PLACE_RE.search(feedback):
            held = None
    return held


def last_action_failed(history: list[dict]) -> bool:
    """True when the environment answered the previous action with "Nothing happens."."""
    return bool(history) and str(history[-1].get("env_feedback") or "").strip().lower().startswith("nothing happens")


class _OwnedPoint(_DecisionPoint):
    """A point that owns whole steps, detected from the raw history; the model is not called for them."""

    marker = re.compile(r"(?!x)x")  # never signalled by the model

    def options(self, actions):
        return {_option_key(a): a for a in actions if a != "help"}

    def signal(self, response, options_for, history=None):
        return None

    def owns(self, history: list[dict]) -> dict | None:
        """Extra Jev state when this point owns the step, else None."""
        raise NotImplementedError


class _FailPoint(_OwnedPoint):
    point = 9
    name = "recover"
    question_key = "recovery_action"
    guidance_name = "FAIL"
    guidance_state_key = "recovery_guidance"
    instructions = (
        "The agent's last action (failed_action) had no effect: the environment answered \"Nothing happens.\". "
        "Select the next action toward completing the task. Use episode_history (or agent_view) to understand "
        "the situation, and follow recovery_guidance."
    )
    fallback_message = FAIL_FALLBACK

    def owns(self, history):
        if not last_action_failed(history):
            return None
        return {"failed_action": str(history[-1].get("action") or "")}


class _HoldPoint(_OwnedPoint):
    point = 2
    name = "hold"
    question_key = "next_action"
    guidance_name = "HOLD"
    guidance_state_key = "holding_guidance"
    instructions = (
        "The agent is holding the object named in held_object. Select its next action toward completing the "
        "task: go to an appliance or the destination, clean/heat/cool/use the object, or move/put it. Use "
        "episode_history (or agent_view) to know where appliances and the destination are and what was "
        "already done to the object, and follow holding_guidance."
    )
    fallback_message = HOLD_FALLBACK

    def owns(self, history):
        held = held_object(history)
        return None if held is None else {"held_object": held}


DECISION_POINTS = {2: _HoldPoint(), 6: _SearchPoint(), 7: _PickupPoint(), 9: _FailPoint()}
PROTOCOLS = {2: HOLD_PROTOCOL, 6: SEARCH_PROTOCOL, 7: PICKUP_PROTOCOL, 9: FAIL_PROTOCOL}
# Order in which step-owning points are checked: a failure is handled before the holding phase.
_OWNED_ORDER = (9, 2)


def choose_action(client, point: _DecisionPoint, *, task: str, guidance: str, prompt: str,
                  options: dict[str, str], episode_history: str | None, extra_state: dict | None = None) -> dict:
    observation = _OBSERVATION_RE.search(prompt or "")
    state = {
        "task": task,
        point.guidance_state_key: guidance,
        "current_observation": observation.group(1).strip() if observation else "",
        **(extra_state or {}),
    }
    if episode_history is None:
        # Exactly the model's own view of this step: task, last 2 steps, observation, actions.
        state["agent_view"] = prompt[prompt.find("Your task is to:"):] if "Your task is to:" in prompt else prompt[-6000:]
    else:
        state["episode_history"] = episode_history
    criteria = point.criteria(options)
    raw = client.decide(state=state, questions={
        point.question_key: {"type": "choice", "instructions": point.instructions, "criteria": criteria},
    })
    answer = get_answers(raw)[point.question_key]
    key = answer.get("choice")
    if key not in criteria:
        raise ValueError(f"Invalid {point.question_key} choice: {key}")
    return {"key": key, "action": point.resolve(key, options), "probabilities": answer.get("probabilities"),
            "usage": raw.get("usage") or {}}


# Task Types table label (first column of the skill table) -> ALFWorld task type.
TASK_TYPE_LABELS = {
    "Pick & Place": "pick_and_place",
    "Pick Two & Place": "pick_two_obj_and_place",
    "Examine in Light": "look_at_obj_in_light",
    "Examine in Light detail": "look_at_obj_in_light",
    "Clean & Place": "pick_clean_then_place_in_recep",
    "Heat & Place": "pick_heat_then_place_in_recep",
    "Cool & Place": "pick_cool_then_place_in_recep",
}
TASK_TYPES = {
    "pick_and_place": "Put object X in/on receptacle Y",
    "pick_two_obj_and_place": "Put two instances of X in/on Y",
    "look_at_obj_in_light": "Examine object X under desklamp",
    "pick_clean_then_place_in_recep": "Clean object X and put in/on Y",
    "pick_heat_then_place_in_recep": "Heat object X and put in/on Y",
    "pick_cool_then_place_in_recep": "Cool object X and put in/on Y",
}
_TABLE_ROW_RE = re.compile(r"^\|\s*([^|]+?)\s*\|.*\|\s*$", re.M)
_PICK_TWO_NOTE_RE = re.compile(r"^### Pick Two Object Bookkeeping\n(.+)$", re.M)


def task_type_entries(skill_content: str) -> dict[str, list[str]]:
    """Each task type's verbatim entries from the skill's Task Types table."""
    entries: dict[str, list[str]] = {}
    for match in _TABLE_ROW_RE.finditer(skill_content or ""):
        task_type = TASK_TYPE_LABELS.get(match.group(1))
        if task_type:
            entries.setdefault(task_type, []).append(match.group(0).strip())
    note = _PICK_TWO_NOTE_RE.search(skill_content or "")
    if note:
        entries.setdefault("pick_two_obj_and_place", []).append(note.group(1).strip())
    return entries


def task_type_note(task_type: str, entries: dict[str, list[str]]) -> str:
    lines = [f"## Task Type (controller)", f"The controller identified this task as: {task_type}."]
    if entries.get(task_type):
        lines.append("Matching entries from your skill's Task Types table:")
        lines.extend(entries[task_type])
    return "\n".join(lines)


def choose_task_type(client, *, task: str, initial_observation: str) -> dict:
    raw = client.decide(state={"task": task, "initial_observation": initial_observation}, questions={
        "task_type": {
            "type": "choice",
            "instructions": "Select the ALFWorld task type that this household task belongs to.",
            "criteria": TASK_TYPES,
        },
    })
    answer = get_answers(raw)["task_type"]
    choice = answer.get("choice")
    if choice not in TASK_TYPES:
        raise ValueError(f"Invalid task_type choice: {choice}")
    return {"task_type": choice, "probabilities": answer.get("probabilities"), "usage": raw.get("usage") or {}}


class JevDecisionPolicy:
    """``step_policy`` for ``run_alfworld_batch``: Jev makes the enabled decision points."""

    def __init__(self, client, *, points, max_completion_tokens: int, jev_history: str = "full",
                 guidance: dict[int, str] | None = None):
        if jev_history not in JEV_HISTORY_MODES:
            raise ValueError(f"jev_history must be one of {JEV_HISTORY_MODES}, got {jev_history!r}")
        unknown = set(points) - set(DECISION_POINTS) - {3}
        if unknown:
            raise ValueError(f"unsupported Jev points: {sorted(unknown)}")
        self.client = client
        self.classify_task_type = 3 in points
        self.task_type_entries: dict[str, list[str]] = {}
        self.points = [DECISION_POINTS[p] for p in sorted(points) if p != 3]
        self.max_completion_tokens = max_completion_tokens
        self.jev_history = jev_history
        self.guidance = dict(guidance or {})

    def _ask_model(self, prompt: str, message: str, delta: dict) -> str:
        started = time.monotonic()
        response, usage = chat_target(
            system=_SYSTEM, user=prompt + "\n\n" + message,
            max_completion_tokens=self.max_completion_tokens, retries=5, stage="rollout", timeout=None,
        )
        delta["llm_prompt_tokens"] += int((usage or {}).get("prompt_tokens") or 0)
        delta["llm_completion_tokens"] += int((usage or {}).get("completion_tokens") or 0)
        delta["llm_calls"] += 1
        delta["llm_latency_s"] += time.monotonic() - started
        return response or ""

    @staticmethod
    def _new_delta() -> dict:
        return {"llm_prompt_tokens": 0, "llm_completion_tokens": 0, "llm_calls": 0, "llm_latency_s": 0.0,
                "jev_input_tokens": 0, "jev_output_tokens": 0, "jev_calls": 0, "jev_latency_s": 0.0}

    def _decide(self, point, prompt, meta, history, options, record, delta, extra_state=None):
        started = time.monotonic()
        try:
            episode_history = (format_episode_history(meta.get("initial_observation", ""), history or [])
                               if self.jev_history == "full" else None)
            decision = choose_action(
                self.client, point, task=meta.get("task_description", ""),
                guidance=self.guidance.get(point.point, ""), prompt=prompt, options=options,
                episode_history=episode_history, extra_state=extra_state,
            )
            record["decision"] = {k: decision[k] for k in ("key", "action", "probabilities")}
            delta["jev_input_tokens"] += int(decision["usage"].get("input_tokens") or 0)
            delta["jev_output_tokens"] += int(decision["usage"].get("output_tokens") or 0)
        except Exception as exc:  # noqa: BLE001 - the model decides instead
            record["fallback"] = f"jev_error: {type(exc).__name__}: {exc}"[:300]
        delta["jev_calls"] += 1
        delta["jev_latency_s"] += time.monotonic() - started

    def episode_start(self, meta: dict):
        """#3: classify the task type once; the note goes into every prompt of the episode."""
        if not self.classify_task_type:
            return None
        delta = self._new_delta()
        record = {"jev_task_type": None, "jev_task_type_probabilities": None, "task_type_fallback": None}
        started = time.monotonic()
        try:
            decision = choose_task_type(self.client, task=meta.get("task_description", ""),
                                        initial_observation=meta.get("initial_observation", ""))
            record["jev_task_type"] = decision["task_type"]
            record["jev_task_type_probabilities"] = decision["probabilities"]
            delta["jev_input_tokens"] += int(decision["usage"].get("input_tokens") or 0)
            delta["jev_output_tokens"] += int(decision["usage"].get("output_tokens") or 0)
        except Exception as exc:  # noqa: BLE001 - no note, as in the baseline
            record["task_type_fallback"] = f"jev_error: {type(exc).__name__}: {exc}"[:300]
        delta["jev_calls"] += 1
        delta["jev_latency_s"] += time.monotonic() - started
        # meta["task_type"] comes from the game file name; it is only used for scoring, never sent to Jev.
        record["task_type_correct"] = (record["jev_task_type"] == meta.get("task_type")
                                       if record["jev_task_type"] else None)
        note = task_type_note(record["jev_task_type"], self.task_type_entries) if record["jev_task_type"] else ""
        return note, record, delta

    def before_model(self, prompt: str, meta: dict, history: list[dict] | None = None):
        """#9 / #2: own a whole step detected from the raw history (the model is not called)."""
        history = history or []
        point = extra = None
        for number in _OWNED_ORDER:
            candidate = DECISION_POINTS[number]
            if candidate in self.points:
                extra = candidate.owns(history)
                if extra is not None:
                    point = candidate
                    break
        if point is None:
            return None
        delta = self._new_delta()
        options = point.options(admissible_actions(prompt))
        record = {"point": point.point, "signal": point.name, **extra, "decision": None, "fallback": None,
                  "n_options": len(options), "jev_history": self.jev_history, "history_steps": len(history)}
        if options:
            self._decide(point, prompt, meta, history, options, record, delta, extra_state=extra)
        else:
            record["fallback"] = f"no_{point.name}_actions"
        if record["decision"]:
            return (f"<think>[controller] action selected by Jev</think><action>{record['decision']['action']}</action>",
                    record, delta)
        return self._ask_model(prompt, point.fallback_message, delta), record, delta

    def __call__(self, prompt: str, response: str, meta: dict, history: list[dict] | None = None):
        delta = self._new_delta()
        actions = admissible_actions(prompt)
        point = signal = None
        for candidate in self.points:
            if isinstance(candidate, _OwnedPoint):
                continue  # handled in before_model
            signal = candidate.signal(response, lambda c=candidate: c.options(actions), history)
            if signal:
                point = candidate
                break
        if point is None:
            return response, None, delta
        options = point.options(actions)
        record = {"point": point.point, "signal": signal, "decision": None, "fallback": None,
                  "n_options": len(options), "jev_history": self.jev_history,
                  "history_steps": len(history or []), "signal_response": response[-600:]}
        if options:
            self._decide(point, prompt, meta, history, options, record, delta)
        else:
            record["fallback"] = f"no_{point.name}_actions"
        decision = record["decision"]
        if decision and decision["action"]:
            final = f"<think>[controller] action selected by Jev</think><action>{decision['action']}</action>"
        else:
            final = self._ask_model(prompt, point.none_message() if decision else point.fallback_message, delta)
            if point.marker.search(final):
                # The model signalled again instead of acting; the baseline loop's own fallback applies.
                record["repeat_signal"] = True
            elif decision and point.violates_none(final):
                # Jev decided to take nothing here; the model may not override that.
                record["overridden_action"] = (_ACTION_RE.search(final).group(1).strip())[:200]
                final = _NONE_FALLBACK_ACTION
            # A pickup refusal may produce a search action. Route it through #6 once;
            # never recurse into #7 or replay an environment action.
            if point.point == 7 and 6 in [p.point for p in self.points]:
                search = DECISION_POINTS[6]
                search_signal = search.signal(final, lambda: search.options(actions), history)
                if search_signal:
                    prior = record
                    options = search.options(actions)
                    record = {"point": 6, "signal": search_signal, "decision": None, "fallback": None,
                              "n_options": len(options), "jev_history": self.jev_history,
                              "history_steps": len(history or []), "signal_response": final[-600:],
                              "previous_controller": prior}
                    if options:
                        self._decide(search, prompt, meta, history, options, record, delta)
                    else:
                        record["fallback"] = "no_search_actions"
                    if record["decision"] and record["decision"]["action"]:
                        final = f"<think>[controller] search after pickup refusal</think><action>{record['decision']['action']}</action>"
                    elif search.marker.search(final):
                        final = self._ask_model(prompt, search.fallback_message, delta)
        return final, record, delta

    def episode_stats(self, conversation: list[dict]) -> dict:
        records = [step["controller"] for step in conversation if step.get("controller")]
        records += [r["previous_controller"] for r in records if r.get("previous_controller")]
        stats = {}
        for point in self.points:
            rows = [r for r in records if r.get("point", 6) == point.point]
            stats[f"{point.name}_requests"] = len(rows)
            stats[f"{point.name}_decisions"] = [r["decision"]["action"] or _NONE_KEY for r in rows if r["decision"]]
            stats[f"{point.name}_fallbacks"] = sum(1 for r in rows if r["fallback"])
            stats[f"{point.name}_direct_signals"] = sum(1 for r in rows if r.get("signal") == "direct")
            stats[f"{point.name}_blocked_overrides"] = sum(1 for r in rows if r.get("overridden_action"))
        return stats


class SearchActionPolicy(JevDecisionPolicy):
    """#6 only (kept for existing callers)."""

    def __init__(self, client, *, max_completion_tokens: int, jev_history: str = "full", guidance: str = ""):
        super().__init__(client, points=[6], max_completion_tokens=max_completion_tokens,
                         jev_history=jev_history, guidance={6: guidance})

    @property
    def search_guidance(self) -> str:
        return self.guidance.get(6, "")


def is_search_request(response: str) -> bool:
    return bool(_SearchPoint.marker.search(response or ""))
