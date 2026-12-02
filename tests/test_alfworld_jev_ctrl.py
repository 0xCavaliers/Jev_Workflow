from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from skillopt.envs.alfworld import rollout
from skillopt.envs.alfworld_jev_ctrl import controller

SKILL_V2 = Path(__file__).resolve().parents[1] / "ckpt" / "alfworld_jev_ctrl" / "gpt5.5_skill_search6_v2.md"
PROMPT = (
    "## Skill Knowledge\n...\n"
    "You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: put a mug in cabinet.\n"
    "Prior to this step, you have already taken 2 step(s). ...\n"
    "You are now at step 3 and your current observation is: On the countertop 1, you see a knife 1.\n"
    "Your admissible actions of the current situation are: ['go to cabinet 1'\n 'go to cabinet 2'\n"
    " 'go to countertop 1'\n 'open drawer 1'\n 'take knife 1 from countertop 1'\n 'inventory'\n 'look'].\n\nNow it's your turn"
)
SIGNAL = '<think>no mug here; I think the cabinet is best</think><search_request>{"candidate": "cabinet 2"}</search_request>'
USAGE = {"prompt_tokens": 50, "completion_tokens": 5}
META = {"task_description": "put a mug in cabinet.", "initial_observation": "You are in a room."}


class FakeJev:
    def __init__(self, choice="go_to_cabinet_2", error=None):
        self.choice, self.error, self.calls = choice, error, []

    def decide(self, *, state, questions):
        self.calls.append({"state": state, "questions": questions})
        if self.error:
            raise self.error
        return {"answers": {"search_action": {"choice": self.choice}},
                "usage": {"input_tokens": 300, "output_tokens": 20}}


class SkillSplitTests(unittest.TestCase):
    def test_v2_skill_moves_search_rules_to_jev(self):
        model, guidance = controller.split_search_guidance(SKILL_V2.read_text(encoding="utf-8"))
        for rule in ("searched set", "Strict Search Ledger", "Pick-Two Phase Memory", "Prioritize semantically",
                     "check/open it early"):
            self.assertNotIn(rule, model)
            self.assertIn(rule, guidance)
        for rule in ("Grab immediately", "Direct delivery", "Transform before placing"):
            self.assertIn(rule, model)
        self.assertIn("<!-- SLOW_UPDATE_START -->", model)
        self.assertNotIn("JEV_SEARCH_GUIDANCE", model)

    def test_skill_without_markers_is_unchanged(self):
        self.assertEqual(controller.split_search_guidance("plain"), ("plain", ""))


class OptionTests(unittest.TestCase):
    def test_options_are_admissible_goto_and_open_actions(self):
        options = controller.search_options(controller.admissible_actions(PROMPT))
        self.assertEqual(sorted(options.values()),
                         ["go to cabinet 1", "go to cabinet 2", "go to countertop 1", "open drawer 1"])
        self.assertEqual(options["go_to_cabinet_2"], "go to cabinet 2")


class PolicyTests(unittest.TestCase):
    def make(self, jev, mode="full"):
        return controller.SearchActionPolicy(jev, max_completion_tokens=100, jev_history=mode, guidance="GUIDE")

    def test_direct_action_passes_through(self):
        jev = FakeJev()
        response, record, delta = self.make(jev)(PROMPT, "<think>t</think><action>take knife 1 from countertop 1</action>", META, [])
        self.assertIsNone(record)
        self.assertEqual((delta["jev_calls"], jev.calls), (0, []))

    def test_jev_action_is_executed_without_asking_model(self):
        jev = FakeJev("go_to_cabinet_2")
        history = [{"step": 0, "action": "go to countertop 1", "env_feedback": "On the countertop 1, you see a knife 1."}]
        with patch.object(controller, "chat_target") as ask:
            response, record, delta = self.make(jev)(PROMPT, SIGNAL, META, history)
        ask.assert_not_called()
        self.assertEqual(rollout._extract_action(response), "go to cabinet 2")
        self.assertEqual(record["decision"]["action"], "go to cabinet 2")
        self.assertEqual((delta["jev_calls"], delta["jev_input_tokens"], delta["llm_calls"]), (1, 300, 0))
        state = jev.calls[0]["state"]
        # No model-written content reaches Jev.
        self.assertNotIn("candidate", str(state))
        self.assertNotIn("I think the cabinet is best", str(state))
        self.assertEqual(state["search_guidance"], "GUIDE")
        self.assertIn("[step 1] > go to countertop 1", state["episode_history"])
        self.assertEqual(jev.calls[0]["questions"]["search_action"]["criteria"]["open_drawer_1"], "open drawer 1")

    def test_direct_empty_handed_move_is_routed_to_jev(self):
        for direct in ("<think>go back</think><action>go to countertop 1</action>",
                       "<think>open it</think><action>open drawer 1</action>"):
            jev = FakeJev("go_to_cabinet_2")
            with patch.object(controller, "chat_target") as ask:
                response, record, _ = self.make(jev)(PROMPT, direct, META, [])
            ask.assert_not_called()
            self.assertEqual(record["signal"], "direct")
            self.assertEqual(rollout._extract_action(response), "go to cabinet 2")
            # The model's own target and reasoning are not passed to Jev.
            self.assertNotIn("go back", str(jev.calls[0]["state"]))
            self.assertNotIn("open it", str(jev.calls[0]["state"]))

    def test_move_while_holding_is_not_search(self):
        jev = FakeJev()
        picked = [{"step": 0, "action": "take knife 1 from countertop 1",
                   "env_feedback": "You pick up the knife 1 from the countertop 1."}]
        text = "<think>t</think><action>go to cabinet 1</action>"
        response, record, _ = self.make(jev)(PROMPT, text, META, picked)
        self.assertIsNone(record)
        self.assertEqual((response, jev.calls), (text, []))

    def test_inadmissible_direct_move_behaves_as_baseline(self):
        jev = FakeJev()
        text = "<think>t</think><action>go to sofa 1</action>"
        no_moves = PROMPT.replace("'go to cabinet 1'\n 'go to cabinet 2'\n 'go to countertop 1'\n 'open drawer 1'", "'look'")
        response, record, _ = self.make(jev)(no_moves, text, META, [])
        self.assertIsNone(record)
        self.assertEqual(jev.calls, [])

    def test_search_protocol_has_no_known_location_exception(self):
        self.assertNotIn("appliance or destination you already know", controller.SEARCH_PROTOCOL)
        self.assertIn("visit an appliance or the destination", controller.SEARCH_PROTOCOL)

    def test_recent2_gives_jev_the_model_view(self):
        jev = FakeJev()
        self.make(jev, "recent2")(PROMPT, SIGNAL, META, [{"step": 0, "action": "look", "env_feedback": "x"}])
        state = jev.calls[0]["state"]
        self.assertNotIn("episode_history", state)
        self.assertTrue(state["agent_view"].startswith("Your task is to:"))
        self.assertNotIn("I think the cabinet", state["agent_view"])

    def test_jev_failure_lets_model_decide(self):
        for jev in (FakeJev(error=RuntimeError("down")), FakeJev("go_to_fridge_1")):
            reply = ("<think>t</think><action>open drawer 1</action>", USAGE)
            with patch.object(controller, "chat_target", return_value=reply) as ask:
                response, record, delta = self.make(jev)(PROMPT, SIGNAL, META, [])
            self.assertIn("jev_error", record["fallback"])
            self.assertIsNone(record["decision"])
            self.assertIn("Choose the next place to search yourself", ask.call_args.kwargs["user"])
            self.assertEqual(rollout._extract_action(response), "open drawer 1")
            self.assertEqual((delta["jev_calls"], delta["llm_calls"]), (1, 1))

    def test_history_is_bounded(self):
        long = [{"step": i, "action": f"go to shelf {i}", "env_feedback": "x" * 1000} for i in range(60)]
        text = controller.format_episode_history("You are in a room.", long)
        self.assertLessEqual(len(text), controller._MAX_HISTORY_CHARS + 100)
        self.assertTrue(text.startswith("[start] You are in a room."))

    def test_invalid_history_mode_rejected(self):
        with self.assertRaises(ValueError):
            controller.SearchActionPolicy(FakeJev(), max_completion_tokens=1, jev_history="all")


SKILL_P7 = Path(__file__).resolve().parents[1] / "ckpt" / "alfworld_jev_ctrl" / "gpt5.5_skill_pickup7.md"
BASELINE_SKILL = Path(__file__).resolve().parents[1] / "ckpt" / "alfworld" / "gpt5.5_skill.md"
PICKUP_PROMPT = PROMPT.replace("'take knife 1 from countertop 1'",
                               "'take knife 1 from countertop 1'\n 'take mug 2 from countertop 1'")
PICKUP_SIGNAL = "<think>a mug and a knife are here</think><pickup_request>take mug 2</pickup_request>"


class PickupJev(FakeJev):
    def decide(self, *, state, questions):
        self.calls.append({"state": state, "questions": questions})
        if self.error:
            raise self.error
        return {"answers": {"pickup_action": {"choice": self.choice}},
                "usage": {"input_tokens": 200, "output_tokens": 10}}


class PickupPointTests(unittest.TestCase):
    def make(self, jev, mode="full"):
        return controller.JevDecisionPolicy(jev, points=[7], max_completion_tokens=100, jev_history=mode,
                                            guidance={7: "PICK"})

    def test_p7_skill_moves_only_pickup_rules(self):
        skill = SKILL_P7.read_text(encoding="utf-8")
        model, guidance = controller.split_guidance(skill, "PICKUP")
        self.assertNotIn("Pick up only the exact requested object type", model)
        self.assertIn("Pick up only the exact requested object type", guidance)
        # Search rules stay with the model, as in the baseline.
        for rule in ("Strict Search Ledger", "Prioritize semantically", "searched set", "Pick-Two Phase Memory"):
            self.assertIn(rule, model)
        self.assertEqual(controller.split_guidance(skill, "SEARCH")[1], "")
        # Every guidance line is baseline text, not a new rule.
        baseline = BASELINE_SKILL.read_text(encoding="utf-8")
        for line in guidance.splitlines()[1:]:
            text = line.lstrip("- ").replace("**Grab immediately**: ", "")
            if text.strip():
                self.assertIn(text.strip().rstrip("."), baseline)

    def test_options_are_take_actions_plus_none(self):
        options = controller.pickup_options(controller.admissible_actions(PICKUP_PROMPT))
        self.assertEqual(sorted(options.values()), ["take knife 1 from countertop 1", "take mug 2 from countertop 1"])
        jev = PickupJev("take_mug_2_from_countertop_1")
        with patch.object(controller, "chat_target") as ask:
            response, record, delta = self.make(jev)(PICKUP_PROMPT, PICKUP_SIGNAL, META, [])
        ask.assert_not_called()
        self.assertEqual(rollout._extract_action(response), "take mug 2 from countertop 1")
        self.assertEqual((record["point"], record["decision"]["key"]), (7, "take_mug_2_from_countertop_1"))
        criteria = jev.calls[0]["questions"]["pickup_action"]["criteria"]
        self.assertIn("none", criteria)
        state = jev.calls[0]["state"]
        self.assertEqual(state["pickup_guidance"], "PICK")
        self.assertNotIn("take mug 2</pickup_request>", str(state))
        self.assertNotIn("a mug and a knife are here", str(state))
        self.assertEqual((delta["jev_calls"], delta["llm_calls"]), (1, 0))

    def test_none_asks_model_for_another_action(self):
        jev = PickupJev("none")
        reply = ("<think>t</think><action>go to cabinet 1</action>", USAGE)
        with patch.object(controller, "chat_target", return_value=reply) as ask:
            response, record, delta = self.make(jev)(PICKUP_PROMPT, PICKUP_SIGNAL, META, [])
        self.assertIn("should be taken for this task", ask.call_args.kwargs["user"])
        self.assertEqual(rollout._extract_action(response), "go to cabinet 1")
        self.assertIsNone(record["decision"]["action"])
        self.assertIsNone(record["fallback"])
        self.assertEqual((delta["jev_calls"], delta["llm_calls"]), (1, 1))

    def test_p7_ignores_search_marker_and_other_actions(self):
        jev = PickupJev()
        policy = self.make(jev)
        for text in (SIGNAL, "<think>t</think><action>go to cabinet 1</action>"):
            response, record, _ = policy(PICKUP_PROMPT, text, META, [])
            self.assertIsNone(record)
            self.assertEqual(response, text)
        self.assertEqual(jev.calls, [])

    def test_direct_take_is_routed_to_jev(self):
        jev = PickupJev("take_mug_2_from_countertop_1")
        direct = "<think>I will take the knife</think><action>take knife 1 from countertop 1</action>"
        with patch.object(controller, "chat_target") as ask:
            response, record, delta = self.make(jev)(PICKUP_PROMPT, direct, META, [])
        ask.assert_not_called()
        self.assertEqual(record["signal"], "direct")
        self.assertEqual(rollout._extract_action(response), "take mug 2 from countertop 1")
        # The model's own choice of object is not passed to Jev.
        self.assertNotIn("knife 1</action>", str(jev.calls[0]["state"]))
        self.assertNotIn("I will take the knife", str(jev.calls[0]["state"]))

    def test_direct_take_without_options_behaves_as_baseline(self):
        jev = PickupJev()
        text = "<think>t</think><action>take spoon 1 from drawer 1</action>"
        response, record, _ = self.make(jev)(PROMPT.replace("'take knife 1 from countertop 1'", "'look'"), text, META, [])
        self.assertIsNone(record)
        self.assertEqual(response, text)
        self.assertEqual(jev.calls, [])

    def test_take_after_none_is_blocked(self):
        jev = PickupJev("none")
        reply = ("<think>t</think><action>take knife 1 from countertop 1</action>", USAGE)
        with patch.object(controller, "chat_target", return_value=reply):
            response, record, _ = self.make(jev)(PICKUP_PROMPT, PICKUP_SIGNAL, META, [])
        self.assertEqual(rollout._extract_action(response), "look")
        self.assertEqual(record["overridden_action"], "take knife 1 from countertop 1")

    def test_episode_stats_per_point(self):
        policy = self.make(PickupJev())
        conv = [{"controller": {"point": 7, "decision": {"action": None}, "fallback": None}},
                {"controller": {"point": 7, "decision": {"action": "take mug 2 from countertop 1"}, "fallback": None}},
                {"controller": {"point": 7, "decision": None, "fallback": "jev_error: x"}}]
        conv[1]["controller"]["signal"] = "direct"
        conv[0]["controller"]["overridden_action"] = "take knife 1 from countertop 1"
        stats = policy.episode_stats(conv)
        self.assertEqual(stats, {"pickup_requests": 3, "pickup_decisions": ["none", "take mug 2 from countertop 1"],
                                 "pickup_fallbacks": 1, "pickup_direct_signals": 1, "pickup_blocked_overrides": 1})

    def test_unknown_point_rejected(self):
        with self.assertRaises(ValueError):
            controller.JevDecisionPolicy(PickupJev(), points=[42], max_completion_tokens=1)


SKILL_H2 = Path(__file__).resolve().parents[1] / "ckpt" / "alfworld_jev_ctrl" / "gpt5.5_skill_hold2.md"
HOLD_PROMPT = PROMPT.replace("'take knife 1 from countertop 1'", "'move mug 1 to countertop 1'\n 'heat mug 1 with microwave 1'")
PICKED = {"step": 0, "action": "take mug 1 from countertop 1", "env_feedback": "You pick up the mug 1 from the countertop 1."}
PLACED = {"step": 1, "action": "move mug 1 to cabinet 1", "env_feedback": "You move the mug 1 to the cabinet 1."}


class HoldJev(FakeJev):
    def decide(self, *, state, questions):
        self.calls.append({"state": state, "questions": questions})
        if self.error:
            raise self.error
        return {"answers": {"next_action": {"choice": self.choice}}, "usage": {"input_tokens": 400, "output_tokens": 15}}


class HoldPointTests(unittest.TestCase):
    def make(self, jev, points=(2,)):
        return controller.JevDecisionPolicy(jev, points=list(points), max_completion_tokens=100, guidance={2: "HOLD"})

    def test_held_object_tracks_env_messages(self):
        self.assertIsNone(controller.held_object([]))
        self.assertEqual(controller.held_object([PICKED]), "mug 1")
        self.assertIsNone(controller.held_object([PICKED, PLACED]))
        heated = {"step": 1, "action": "heat mug 1 with microwave 1", "env_feedback": "You heat the mug 1 using the microwave 1."}
        self.assertEqual(controller.held_object([PICKED, heated]), "mug 1")

    def test_holding_step_is_owned_by_jev_with_all_admissible_actions(self):
        jev = HoldJev("heat_mug_1_with_microwave_1")
        with patch.object(controller, "chat_target") as ask:
            owned = self.make(jev).before_model(HOLD_PROMPT, META, [PICKED])
        ask.assert_not_called()
        response, record, delta = owned
        self.assertEqual(rollout._extract_action(response), "heat mug 1 with microwave 1")
        self.assertEqual((record["point"], record["held_object"]), (2, "mug 1"))
        criteria = jev.calls[0]["questions"]["next_action"]["criteria"]
        self.assertEqual(set(criteria.values()), set(controller.admissible_actions(HOLD_PROMPT)))
        state = jev.calls[0]["state"]
        self.assertEqual((state["held_object"], state["holding_guidance"]), ("mug 1", "HOLD"))
        self.assertEqual((delta["jev_calls"], delta["llm_calls"]), (1, 0))

    def test_empty_hands_leave_step_to_model(self):
        jev = HoldJev()
        policy = self.make(jev)
        self.assertIsNone(policy.before_model(HOLD_PROMPT, META, []))
        self.assertIsNone(policy.before_model(HOLD_PROMPT, META, [PICKED, PLACED]))
        self.assertEqual(jev.calls, [])

    def test_hold_jev_error_lets_model_decide(self):
        reply = ("<think>t</think><action>move mug 1 to countertop 1</action>", USAGE)
        with patch.object(controller, "chat_target", return_value=reply) as ask:
            response, record, delta = self.make(HoldJev(error=RuntimeError("down"))).before_model(HOLD_PROMPT, META, [PICKED])
        self.assertIn("jev_error", record["fallback"])
        self.assertIn("You are holding an object", ask.call_args.kwargs["user"])
        self.assertEqual(rollout._extract_action(response), "move mug 1 to countertop 1")

    def test_hold_off_when_point_disabled(self):
        policy = controller.JevDecisionPolicy(FakeJev(), points=[6], max_completion_tokens=1)
        self.assertIsNone(policy.before_model(HOLD_PROMPT, META, [PICKED]))

    def test_h2_skill_moves_only_holding_rules(self):
        skill = SKILL_H2.read_text(encoding="utf-8")
        model, guidance = controller.split_guidance(skill, "HOLD")
        for rule in ("Transform before placing", "Direct delivery", "Use direct admissible appliance",
                     "Skipping state changes", "Examine in Light detail"):
            self.assertNotIn(rule, model)
            self.assertIn(rule, guidance)
        for rule in ("Strict Search Ledger", "Grab immediately", "Pick up only the exact"):
            self.assertIn(rule, model)
        baseline = BASELINE_SKILL.read_text(encoding="utf-8")
        for line in guidance.splitlines()[2:]:
            if line.strip():
                self.assertIn(line.strip(), baseline)

    def test_batch_loop_skips_model_while_holding(self):
        jev = HoldJev("heat_mug_1_with_microwave_1")
        policy = self.make(jev)

        class HoldEnv(FakeEnv):
            def step(self, actions):
                self.n += 1
                self.actions.append(rollout._extract_action(actions[0]))
                fb = "You pick up the mug 1 from the countertop 1." if self.n == 1 else "You heat the mug 1 using the microwave 1."
                return {"text": [HOLD_PROMPT], "anchor": [fb]}, [0.0], [self.n >= 2], [{"won": self.n >= 2}]

        env = HoldEnv()
        replies = iter([("<think>t</think><action>take mug 1 from countertop 1</action>", USAGE)])
        with tempfile.TemporaryDirectory() as out, \
                patch.object(rollout, "chat_target", side_effect=lambda **_: next(replies)):
            (row,) = rollout.run_alfworld_batch(env, "skill", max_steps=5, out_root=out,
                                                max_api_workers=1, result_ids=["e0"], step_policy=policy)
        self.assertEqual(env.actions, ["take mug 1 from countertop 1", "heat mug 1 with microwave 1"])
        self.assertEqual((row["llm_calls"], row["jev_calls"], row["hold_requests"]), (1, 1, 1))
        self.assertEqual(row["hold_decisions"], ["heat mug 1 with microwave 1"])


SKILL_F9 = Path(__file__).resolve().parents[1] / "ckpt" / "alfworld_jev_ctrl" / "gpt5.5_skill_fail9.md"
FAILED = {"step": 0, "action": "open drawer 9", "env_feedback": "Nothing happens."}


class FailJev(FakeJev):
    def decide(self, *, state, questions):
        self.calls.append({"state": state, "questions": questions})
        if self.error:
            raise self.error
        return {"answers": {"recovery_action": {"choice": self.choice}}, "usage": {"input_tokens": 350, "output_tokens": 12}}


class FailPointTests(unittest.TestCase):
    def make(self, jev, points=(9,)):
        return controller.JevDecisionPolicy(jev, points=list(points), max_completion_tokens=100, guidance={9: "FAIL", 2: "HOLD"})

    def test_last_action_failed(self):
        self.assertFalse(controller.last_action_failed([]))
        self.assertTrue(controller.last_action_failed([FAILED]))
        ok = {"step": 1, "action": "go to cabinet 1", "env_feedback": "You arrive at cabinet 1."}
        self.assertFalse(controller.last_action_failed([FAILED, ok]))

    def test_step_after_failure_is_owned_by_jev(self):
        jev = FailJev("open_drawer_1")
        with patch.object(controller, "chat_target") as ask:
            response, record, delta = self.make(jev).before_model(PROMPT, META, [FAILED])
        ask.assert_not_called()
        self.assertEqual(rollout._extract_action(response), "open drawer 1")
        self.assertEqual((record["point"], record["failed_action"]), (9, "open drawer 9"))
        criteria = jev.calls[0]["questions"]["recovery_action"]["criteria"]
        self.assertEqual(set(criteria.values()), set(controller.admissible_actions(PROMPT)))
        state = jev.calls[0]["state"]
        self.assertEqual((state["failed_action"], state["recovery_guidance"]), ("open drawer 9", "FAIL"))
        self.assertEqual((delta["jev_calls"], delta["llm_calls"]), (1, 0))

    def test_normal_step_left_to_model(self):
        jev = FailJev()
        ok = {"step": 0, "action": "go to cabinet 1", "env_feedback": "You arrive at cabinet 1."}
        self.assertIsNone(self.make(jev).before_model(PROMPT, META, [ok]))
        self.assertEqual(jev.calls, [])

    def test_failure_takes_precedence_over_holding(self):
        jev = FailJev("go_to_cabinet_1")
        failed_while_holding = [PICKED, {"step": 1, "action": "heat mug 1 with fridge 1", "env_feedback": "Nothing happens."}]
        _, record, _ = self.make(jev, points=(2, 9)).before_model(HOLD_PROMPT, META, failed_while_holding)
        self.assertEqual(record["point"], 9)
        self.assertIn("recovery_action", jev.calls[0]["questions"])

    def test_fail_jev_error_lets_model_decide(self):
        reply = ("<think>t</think><action>look</action>", USAGE)
        with patch.object(controller, "chat_target", return_value=reply) as ask:
            response, record, _ = self.make(FailJev(error=RuntimeError("down"))).before_model(PROMPT, META, [FAILED])
        self.assertIn("jev_error", record["fallback"])
        self.assertIn("Your last action had no effect", ask.call_args.kwargs["user"])
        self.assertEqual(rollout._extract_action(response), "look")

    def test_f9_skill_keeps_baseline_and_copies_rules(self):
        skill = SKILL_F9.read_text(encoding="utf-8")
        model, guidance = controller.split_guidance(skill, "FAIL")
        self.assertEqual(model.strip(), BASELINE_SKILL.read_text(encoding="utf-8").strip())
        baseline = BASELINE_SKILL.read_text(encoding="utf-8")
        for line in guidance.splitlines()[2:]:
            if line.strip():
                self.assertIn(line.strip(), baseline)

    def test_batch_loop_jev_acts_after_failure(self):
        jev = FailJev("go_to_cabinet_1")
        policy = self.make(jev)

        class FailEnv(FakeEnv):
            def step(self, actions):
                self.n += 1
                self.actions.append(rollout._extract_action(actions[0]))
                fb = "Nothing happens." if self.n == 1 else "You arrive at cabinet 1."
                return {"text": [PROMPT], "anchor": [fb]}, [0.0], [self.n >= 2], [{"won": self.n >= 2}]

        env = FailEnv()
        replies = iter([("<think>t</think><action>open drawer 9</action>", USAGE)])
        with tempfile.TemporaryDirectory() as out, \
                patch.object(rollout, "chat_target", side_effect=lambda **_: next(replies)):
            (row,) = rollout.run_alfworld_batch(env, "skill", max_steps=5, out_root=out,
                                                max_api_workers=1, result_ids=["e0"], step_policy=policy)
        self.assertEqual(env.actions, ["open drawer 9", "go to cabinet 1"])
        self.assertEqual((row["llm_calls"], row["jev_calls"], row["recover_requests"]), (1, 1, 1))
        self.assertEqual(row["recover_decisions"], ["go to cabinet 1"])


class TypeJev(FakeJev):
    def decide(self, *, state, questions):
        self.calls.append({"state": state, "questions": questions})
        if self.error:
            raise self.error
        return {"answers": {"task_type": {"choice": self.choice, "probabilities": {self.choice: 0.9}}},
                "usage": {"input_tokens": 120, "output_tokens": 8}}


class TaskTypePointTests(unittest.TestCase):
    META3 = {"task_description": "put a mug in cabinet.", "initial_observation": "You are in a room.",
             "task_type": "pick_and_place", "gamefile": "x/pick_and_place_simple-Mug/game.tw-pddl"}

    def make(self, jev):
        policy = controller.JevDecisionPolicy(jev, points=[3], max_completion_tokens=1)
        policy.task_type_entries = controller.task_type_entries(BASELINE_SKILL.read_text(encoding="utf-8"))
        return policy

    def test_entries_cover_every_type_verbatim(self):
        baseline = BASELINE_SKILL.read_text(encoding="utf-8")
        entries = controller.task_type_entries(baseline)
        self.assertEqual(set(entries), set(controller.TASK_TYPES))
        for lines in entries.values():
            for line in lines:
                self.assertIn(line, baseline)

    def test_classification_note_and_scoring(self):
        jev = TypeJev("pick_and_place")
        note, record, delta = self.make(jev).episode_start(self.META3)
        self.assertIn("identified this task as: pick_and_place", note)
        self.assertIn("| Pick & Place |", note)
        self.assertNotIn("Heat & Place", note)
        self.assertEqual((record["jev_task_type"], record["task_type_correct"]), ("pick_and_place", True))
        self.assertEqual((delta["jev_calls"], delta["jev_input_tokens"]), (1, 120))
        state = jev.calls[0]["state"]
        # The game file name encodes the answer and is never sent to Jev.
        self.assertEqual(set(state), {"task", "initial_observation"})
        self.assertNotIn("pick_and_place_simple", str(state))

    def test_wrong_type_is_scored(self):
        _, record, _ = self.make(TypeJev("pick_heat_then_place_in_recep")).episode_start(self.META3)
        self.assertFalse(record["task_type_correct"])

    def test_failure_adds_no_note(self):
        for jev in (TypeJev(error=RuntimeError("down")), TypeJev("cook")):
            note, record, delta = self.make(jev).episode_start(self.META3)
            self.assertEqual(note, "")
            self.assertIn("jev_error", record["task_type_fallback"])
            self.assertIsNone(record["task_type_correct"])

    def test_point3_alone_does_not_touch_steps(self):
        policy = self.make(TypeJev())
        self.assertIsNone(policy.before_model(PROMPT, META, [FAILED]))
        text = "<think>t</think><action>go to cabinet 1</action>"
        self.assertEqual(policy(PROMPT, text, META, [])[0], text)

    def test_batch_loop_prepends_note_to_every_prompt(self):
        jev = TypeJev("pick_and_place")
        policy = self.make(jev)
        prompts = []

        def reply(**kwargs):
            prompts.append(kwargs["user"])
            return "<think>t</think><action>go to cabinet 1</action>", USAGE

        with tempfile.TemporaryDirectory() as out, patch.object(rollout, "chat_target", side_effect=reply):
            (row,) = rollout.run_alfworld_batch(FakeEnv(), "SKILL", max_steps=5, out_root=out,
                                                max_api_workers=1, result_ids=["e0"], step_policy=policy)
        self.assertEqual(len(prompts), 2)
        for prompt in prompts:
            self.assertIn("identified this task as: pick_and_place", prompt)
            self.assertTrue(prompt.index("SKILL") < prompt.index("## Task Type (controller)"))
        self.assertEqual((row["jev_task_type"], row["task_type_correct"], row["jev_calls"]), ("pick_and_place", True, 1))


class AdapterSkillTests(unittest.TestCase):
    def run_adapter(self, points, skill_path):
        from skillopt.envs.alfworld_jev_ctrl import adapter as adapter_mod
        from skillopt.envs.alfworld.adapter import ALFWorldAdapter
        adapter = adapter_mod.ALFWorldJevCtrlAdapter.__new__(adapter_mod.ALFWorldJevCtrlAdapter)
        adapter.jev_points = points
        adapter.policy = controller.JevDecisionPolicy(FakeJev(), points=points, max_completion_tokens=1)
        seen = {}
        with patch.object(ALFWorldAdapter, "rollout", lambda self, env, skill, out, **kw: seen.setdefault("skill", skill)):
            adapter.rollout(None, skill_path.read_text(encoding="utf-8"), "/tmp/unused")
        return seen["skill"], adapter.policy.guidance

    def test_p7_model_skill_and_guidance(self):
        skill, guidance = self.run_adapter([7], SKILL_P7)
        self.assertIn("Pickup Decision Protocol", skill)
        self.assertNotIn("Search Decision Protocol", skill)
        self.assertIn("Strict Search Ledger", skill)
        self.assertIn("Pick up only the exact requested", guidance[7])

    def test_p6_model_skill_and_guidance(self):
        skill, guidance = self.run_adapter([6], SKILL_V2)
        self.assertIn("Search Decision Protocol", skill)
        self.assertNotIn("Pickup Decision Protocol", skill)
        self.assertIn("Strict Search Ledger", guidance[6])

    def test_missing_guidance_block_is_an_error(self):
        with self.assertRaises(ValueError):
            self.run_adapter([7], SKILL_V2)


class FakeEnv:
    def __init__(self):
        self.n = 0
        self.actions = []

    def reset(self, _):
        return {"text": [PROMPT], "anchor": ["Your task is to: put a mug in cabinet."]}, \
               [{"extra.gamefile": "x/pick_and_place_simple-Mug/game.tw-pddl"}]

    def step(self, actions):
        self.n += 1
        self.actions.append(rollout._extract_action(actions[0]))
        return {"text": [PROMPT], "anchor": ["You arrive at cabinet 2."]}, [0.0], [self.n >= 2], [{"won": self.n >= 2}]


class BatchIntegrationTests(unittest.TestCase):
    def test_batch_loop_executes_jev_action_and_records_costs(self):
        jev = FakeJev("go_to_cabinet_2")
        policy = controller.SearchActionPolicy(jev, max_completion_tokens=100, guidance="G")
        # Step 1: the model moves directly (still routed to Jev); step 2: the model sends the marker.
        replies = iter([("<think>t</think><action>go to countertop 1</action>", USAGE), (SIGNAL, USAGE)])
        env = FakeEnv()
        with tempfile.TemporaryDirectory() as out, \
                patch.object(rollout, "chat_target", side_effect=lambda **_: next(replies)):
            (row,) = rollout.run_alfworld_batch(env, "skill", max_steps=5, out_root=out,
                                                max_api_workers=1, result_ids=["e0"], step_policy=policy)
        self.assertEqual(env.actions, ["go to cabinet 2", "go to cabinet 2"])
        self.assertEqual((row["hard"], row["n_steps"], row["llm_calls"], row["jev_calls"]), (1, 2, 2, 2))
        self.assertEqual(row["search_decisions"], ["go to cabinet 2", "go to cabinet 2"])
        self.assertEqual((row["search_fallbacks"], row["search_direct_signals"]), (0, 1))
        self.assertIn("[step 1] > go to cabinet 2\nYou arrive at cabinet 2.", jev.calls[1]["state"]["episode_history"])


if __name__ == "__main__":
    unittest.main()
