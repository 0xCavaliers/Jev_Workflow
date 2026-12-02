import os
import time

from skillopt.envs.officeqa.adapter import OfficeQAAdapter
from skillopt.envs.officeqa.metrics import write_summary
from skillopt.envs.officeqa_jev_ctrl.rollout import run_batch
from skillopt.model import configure_openai_compatible
from skillopt.model.jev_client import _load_project_dotenv


_JEV_DEFAULTS = {
    "jev_points": [3, 6, 7, 8, 9, 10],
    "sufficiency_threshold": 0.70,
    "verification_threshold": 0.60,
    "modifier_threshold": 0.50,
    "max_sufficiency_checks": 3,
    "max_sufficiency_checks_with_termination": 6,
    "min_checks_before_termination": 2,
    "max_verification_revisions": 1,
    "code_recheck": True,
    "verification_backend": "jev",
    "max_recheck_revisions": 1,
    "max_protocol_retries": 2,
    "max_recoveries": 3,
    "jev_model": "jev-latest",
    "jev_endpoint": "https://api.typesafe.ai/v1/systemone",
    "jev_timeout": 60,
    "jev_retries": 3,
}


class OfficeQAJevCtrlAdapter(OfficeQAAdapter):
    def setup(self, cfg):
        _load_project_dotenv()
        configure_openai_compatible(
            base_url=os.environ.get("OPENAI_COMPATIBLE_BASE_URL") or None,
            api_key=os.environ.get("OPENAI_COMPATIBLE_API_KEY") or None,
            model=os.environ.get("OPENAI_COMPATIBLE_MODEL") or None,
        )
        super().setup(cfg)
        if self.search_mode != "offline" or not self.use_local_tools:
            raise ValueError("officeqa_jev_ctrl currently requires offline local tools")
        self.jev_options = {key: cfg.get(key, default) for key, default in _JEV_DEFAULTS.items()}
        self.jev_options["jev_points"] = [int(p) for p in self.jev_options["jev_points"] or []]

    def rollout(self, env_manager, skill_content, out_dir, **kwargs):
        started = time.monotonic()
        results = run_batch(
            list(env_manager), out_dir, skill_content,
            workers=self.workers,
            data_dirs=self.data_dirs,
            max_tool_turns=self.max_tool_turns,
            max_completion_tokens=self.max_completion_tokens,
            diagnostic_mode=kwargs.get("diagnostic_mode", False),
            diagnostic_instruction=kwargs.get("diagnostic_instruction", ""),
            **self.jev_options,
        )
        write_summary(out_dir, results, batch_wall_time_s=round(time.monotonic() - started, 3), workers=self.workers)
        return results
