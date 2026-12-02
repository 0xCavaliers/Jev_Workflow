import os

from skillopt.envs.alfworld.adapter import ALFWorldAdapter
from skillopt.envs.alfworld_jev_ctrl.controller import (
    DECISION_POINTS, PROTOCOLS, JevDecisionPolicy, split_guidance, task_type_entries,
)
from skillopt.model import configure_openai_compatible
from skillopt.model.jev_client import JevClient, _load_project_dotenv


_JEV_DEFAULTS = {
    "jev_points": [6],
    "jev_history": "full",
    "jev_model": "jev-latest",
    "jev_endpoint": "https://api.typesafe.ai/v1/systemone",
    "jev_timeout": 60,
    "jev_retries": 3,
}


class ALFWorldJevCtrlAdapter(ALFWorldAdapter):
    """ALFWorld baseline loop with the enabled decision points (#2, #3, #6, #7, #9) made by Jev."""

    def setup(self, cfg):
        _load_project_dotenv()
        configure_openai_compatible(
            base_url=os.environ.get("OPENAI_COMPATIBLE_BASE_URL") or None,
            api_key=os.environ.get("OPENAI_COMPATIBLE_API_KEY") or None,
            model=os.environ.get("OPENAI_COMPATIBLE_MODEL") or None,
        )
        super().setup(cfg)
        options = {key: cfg.get(key, default) for key, default in _JEV_DEFAULTS.items()}
        self.jev_points = sorted({int(p) for p in options["jev_points"] or []})
        self.policy = None
        if self.jev_points:
            client = JevClient(model=options["jev_model"], endpoint=options["jev_endpoint"],
                               timeout=options["jev_timeout"], retries=options["jev_retries"])
            self.policy = JevDecisionPolicy(client, points=self.jev_points,
                                            max_completion_tokens=self.max_completion_tokens,
                                            jev_history=options["jev_history"])

    def _rollout_kwargs(self) -> dict:
        return {"step_policy": self.policy} if self.policy else {}

    def rollout(self, env_manager, skill_content: str, out_dir: str, **kwargs):
        # Each enabled point's rules go to Jev; the model sees the rest of the skill plus the protocols.
        model_skill = skill_content
        guidance = {}
        for point in self.jev_points:
            if point == 3:
                continue  # #3 keeps the full skill; it only adds a per-episode note
            model_skill, guidance[point] = split_guidance(model_skill, DECISION_POINTS[point].guidance_name)
            if not guidance[point]:
                raise ValueError(f"skill has no JEV_{DECISION_POINTS[point].guidance_name}_GUIDANCE block for #{point}")
        if self.policy:
            self.policy.guidance = guidance
            self.policy.task_type_entries = task_type_entries(model_skill)
            protocols = [PROTOCOLS[p] for p in self.jev_points if p in PROTOCOLS]
            if protocols:
                model_skill = model_skill.rstrip() + "".join("\n\n" + p for p in protocols) + "\n"
        return super().rollout(env_manager, model_skill, out_dir, **kwargs)
