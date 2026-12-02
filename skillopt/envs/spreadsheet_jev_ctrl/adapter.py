from skillopt.envs.spreadsheet_jev_ctrl.gate import GATE_MODES, OutputGate
from skillopt.envs.spreadsheet_jev_ctrl.interpret import TaskInterpreter
from skillopt.envs.spreadsheet_jev_ctrl.probe import ProbeController
from skillopt.envs.spreadsheet_jev_ctrl.sufficiency import SufficiencyGate
from skillopt.envs.spreadsheet_jev_ctrl.verify import RunVerifier
from skillopt.envs.spreadsheetbench.adapter import SpreadsheetBenchAdapter
from skillopt.model.jev_client import JevClient, _load_project_dotenv


_DEFAULTS = {
    "point": 8,
    "gate": "jev",
    "gate_threshold": 0.5,
    "sufficiency_threshold": 0.5,
    "max_probes": 6,
    "verify_threshold": 0.5,
    "max_stop_refusals": 2,
    "max_gate_revisions": 1,
    "jev_model": "jev-latest",
    "jev_endpoint": "https://api.typesafe.ai/v1/systemone",
    "jev_timeout": 60,
    "jev_retries": 3,
}
POINTS = (3, 6, 7, 8)


class SpreadsheetJevCtrlAdapter(SpreadsheetBenchAdapter):
    """SpreadsheetBench loop with a single point or ReAct [6, 8] / [7, 8] combination.

    - ``point: 8``: result-verification gate after execution (code rule, LLM or Jev).
    - ``point: 3``: Jev picks the task category before codegen; the LLM prompt gets that category
      and its skill rules. No gate.
    - ``point: 6`` (mode=react): Jev chooses every workbook inspection from a code-built menu; the
      LLM's own inspection commands are not executed.
    - ``point: 7`` (mode=react): until solution.py is first written, Jev decides after each inspection
      whether the information is enough; the LLM's inspections/writes that contradict it are refused.
    - ``point: 8`` with mode=react: after every solution.py run Jev decides whether the output is done;
      "yes" ends the loop, "no" refuses the LLM's stop (up to ``max_stop_refusals`` times).
    """

    def setup(self, cfg):
        _load_project_dotenv()
        super().setup(cfg)
        options = {key: cfg.get(key, default) for key, default in _DEFAULTS.items()}
        self.point = int(options["point"])
        if self.point not in POINTS:
            raise ValueError(f"point must be one of {POINTS}")
        self.points = {int(p) for p in cfg.get("points", [self.point])}
        if not self.points or not self.points <= set(POINTS):
            raise ValueError(f"points must be a nonempty subset of {POINTS}")
        if len(self.points) > 1 and self.points not in ({6, 8}, {7, 8}):
            raise ValueError("Supported combinations are [6, 8] and [7, 8]")
        react8 = 8 in self.points and self.mode == "react"
        needed = "react" if self.points & {6, 7} or react8 else "multi"
        if self.mode != needed:
            raise ValueError(f"spreadsheet_jev_ctrl point {self.point} needs mode={needed}")
        if react8 and options["gate"] not in ("jev", "llm"):
            raise ValueError("point 8 with mode=react supports gate=jev or gate=llm")
        if 8 in self.points and options["gate"] not in GATE_MODES:
            raise ValueError(f"gate must be one of {GATE_MODES}")
        client = None
        if self.points & {3, 6, 7} or (8 in self.points and options["gate"] == "jev"):
            client = JevClient(model=options["jev_model"], endpoint=options["jev_endpoint"],
                               timeout=options["jev_timeout"], retries=options["jev_retries"])
        self._jev_client = client

        if react8:
            def verify_factory(item, work_dir, input_name, output_name, answer_position, cost):
                import os
                return RunVerifier(client, item=item, input_path=os.path.join(work_dir, input_name),
                                   output_path=os.path.join(work_dir, output_name), work_dir=work_dir,
                                   answer_position=answer_position, cost=cost,
                                   threshold=float(options["verify_threshold"]),
                                   max_rejections=int(options["max_stop_refusals"]),
                                   decider=options["gate"])

            self.post_run_gate_factory = verify_factory
        elif 8 in self.points:
            def factory(item, input_path, answer_position, cost):
                return OutputGate(mode=options["gate"], item=item, input_path=input_path,
                                  answer_position=answer_position, cost=cost, client=client,
                                  threshold=float(options["gate_threshold"]),
                                  max_revisions=int(options["max_gate_revisions"]))

            self.output_gate_factory = factory

        if 6 in self.points:
            def probe_factory(item, work_dir, input_name, output_name, answer_position, cost):
                return ProbeController(client, item=item, work_dir=work_dir, input_name=input_name,
                                       output_name=output_name, answer_position=answer_position, cost=cost)

            self.probe_handler_factory = probe_factory

        if 7 in self.points:
            def sufficiency_factory(item, answer_position, cost):
                return SufficiencyGate(client, item=item, answer_position=answer_position, cost=cost,
                                       threshold=float(options["sufficiency_threshold"]),
                                       max_probes=int(options["max_probes"]))

            self.pre_write_gate_factory = sufficiency_factory

    def rollout(self, env_manager, skill_content: str, out_dir: str, **kwargs):
        if 3 in self.points:
            # The category rules are taken from the skill being evaluated.
            self.task_guidance_factory = TaskInterpreter(self._jev_client, skill_content)
        return super().rollout(env_manager, skill_content, out_dir, **kwargs)
