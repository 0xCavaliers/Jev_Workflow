from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from skillopt.envs.alfworld import rollout
from skillopt.envs.alfworld.metrics import summarize, trajectory_stats


class FakeEnvManager:
    """Two episodes: env 0 wins at step 3, env 1 never finishes."""

    def __init__(self):
        self.step_idx = 0

    def reset(self, _):
        text = ["-= Welcome =-\nYour task is to: put a mug in cabinet."] * 2
        infos = [{"extra.gamefile": "x/pick_and_place_simple-Mug/game.tw-pddl"},
                 {"extra.gamefile": "x/look_at_obj_in_light-Book/game.tw-pddl"}]
        return {"text": text, "anchor": text}, infos

    def step(self, actions):
        self.step_idx += 1
        feedback = ["You arrive at desk 1.", "Nothing happens."]
        dones = [self.step_idx >= 3, False]
        infos = [{"won": self.step_idx >= 3}, {"won": False}]
        return {"text": feedback, "anchor": feedback}, [0.0, 0.0], dones, infos


class TrajectoryStatsTests(unittest.TestCase):
    def test_counts(self):
        steps = [
            {"action": "go to desk 1", "env_feedback": "You arrive at desk 1."},
            {"action": "go to shelf 1", "env_feedback": "You arrive at shelf 1."},
            {"action": "go to desk 1", "env_feedback": "You arrive at desk 1."},
            {"action": "examine desk 1", "env_feedback": "Nothing happens."},
            {"action": "examine desk 1", "env_feedback": "Nothing happens."},
        ]
        stats = trajectory_stats(steps)
        self.assertEqual(stats["n_steps"], 5)
        self.assertEqual(stats["n_goto"], 3)
        self.assertEqual(stats["n_unique_goto"], 2)
        self.assertEqual(stats["revisit_goto"], 1)
        self.assertAlmostEqual(stats["revisit_rate"], 1 / 3)
        self.assertEqual(stats["repeated_actions"], 1)
        self.assertEqual(stats["no_effect_actions"], 2)


class RolloutRecordingTests(unittest.TestCase):
    def test_batch_records_tokens_time_and_efficiency(self):
        usage = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
        reply = ("<think>t</think><action>go to desk 1</action>", usage)
        with tempfile.TemporaryDirectory() as out, \
                patch.object(rollout, "chat_target", return_value=reply):
            results = rollout.run_alfworld_batch(
                FakeEnvManager(), "skill", max_steps=5, out_root=out, max_api_workers=2,
                result_ids=["a", "b"],
            )
            self.assertTrue((Path(out) / "predictions" / "a" / "conversation.json").exists())
        won, timeout = results
        self.assertEqual((won["hard"], won["n_steps"], won["llm_calls"]), (1, 3, 3))
        self.assertEqual(won["llm_prompt_tokens"], 300)
        self.assertEqual(won["llm_total_tokens"], 360)
        self.assertEqual(won["jev_calls"], 0)
        self.assertEqual(timeout["n_steps"], 5)
        self.assertEqual(timeout["no_effect_actions"], 5)
        self.assertEqual(timeout["repeated_actions"], 4)
        self.assertGreaterEqual(timeout["wall_time_s"], won["wall_time_s"])

        summary = summarize(results, batch_wall_time_s=1.0, workers=2)
        self.assertEqual(summary["success_rate"], 0.5)
        self.assertEqual(summary["efficiency"]["steps_per_successful_task"], 3)
        self.assertEqual(summary["cost"]["llm_total_tokens_sum"], 360 + 600)
        self.assertEqual(summary["success_rate_by_type"]["pick_and_place"]["success_rate"], 1.0)
        json.dumps(summary)


class ResumeTests(unittest.TestCase):
    def test_resume_recovers_conversations_and_runs_only_pending(self):
        from skillopt.envs.alfworld import adapter as adapter_mod

        ids = [f"test:{i:04d}" for i in range(5)]
        gamefiles = [f"x/{t}-Obj/game.tw-pddl" for t in
                     ("pick_and_place_simple", "look_at_obj_in_light", "pick_clean_then_place_in_recep",
                      "pick_heat_then_place_in_recep", "pick_two_obj_and_place")]
        batch = adapter_mod.ALFWorldBatchRun(
            env_num=5, eval_dataset="eval_out_of_distribution", seed=0, is_train=False, workers=2,
            specific_gamefiles=gamefiles, result_ids=ids, items=[{"id": i} for i in ids])
        ran = []

        def fake_run(env_manager, **kwargs):
            ran.append(kwargs["result_ids"])
            return [{"id": rid, "hard": 1, "soft": 1.0, "task_type": "x", "n_steps": 4, "revisit_rate": 0.0,
                     "repeated_actions": 0, "no_effect_actions": 0, "llm_calls": 4, "llm_latency_s": 2.0,
                     "llm_prompt_tokens": 10, "llm_completion_tokens": 1, "llm_total_tokens": 11,
                     "jev_input_tokens": 0, "jev_output_tokens": 0, "jev_calls": 0, "wall_time_s": 3.0}
                    for rid in kwargs["result_ids"]]

        with tempfile.TemporaryDirectory() as out:
            for rid, reward in (("test:0000", 10.0), ("test:0001", 0.0)):
                conv_dir = Path(out) / "predictions" / rid
                conv_dir.mkdir(parents=True)
                (conv_dir / "conversation.json").write_text(json.dumps(
                    [{"action": "go to desk 1", "env_feedback": "", "reward": reward, "done": True}]))
            adapter = adapter_mod.ALFWorldAdapter.__new__(adapter_mod.ALFWorldAdapter)
            adapter.workers, adapter.max_steps, adapter.max_api_workers, adapter.max_completion_tokens = 2, 50, 2, 100
            adapter.history_length = 2
            with patch.object(adapter_mod, "build_alfworld_env", return_value=object()), \
                    patch.object(adapter_mod, "run_alfworld_batch", side_effect=fake_run):
                results = adapter.rollout(batch, "skill", out)
            lines = (Path(out) / "results.jsonl").read_text().splitlines()
            summary = json.loads((Path(out) / "metrics_summary.json").read_text())

        self.assertEqual(ran, [["test:0002", "test:0003"], ["test:0004"]])
        self.assertEqual(sorted(r["id"] for r in results), ids)
        self.assertEqual(len(lines), 5)
        recovered = {r["id"]: r for r in results if r.get("recovered")}
        self.assertEqual((recovered["test:0000"]["hard"], recovered["test:0001"]["hard"]), (1, 0))
        self.assertEqual(recovered["test:0000"]["task_type"], "pick_and_place")
        self.assertIsNone(recovered["test:0000"]["llm_calls"])
        self.assertEqual(summary["n_tasks"], 5)
        self.assertEqual(summary["n_tasks_with_cost"], 3)
        self.assertEqual(summary["cost"]["llm_total_tokens_per_task"], 11)


if __name__ == "__main__":
    unittest.main()
