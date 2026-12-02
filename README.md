# When Jev Helps and Hurts

Code for **When Jev Helps and Hurts: Delegating High-Level Decisions in LLM Agent Workflows**.

[Paper](https://arxiv.org/abs/2611.39088) · [HTML](https://arxiv.org/html/2611.39088v1) · [Release scope](docs/release_scope.md)

Tongxi Wu, Kai Chen, Yukun Wang, Xinfeng Li, Yanqi Bao, and Yang Gao

## Overview

Which decisions should an LLM agent delegate to a specialized decision model?
We study selected high-level decisions across OfficeQA Pro, ALFWorld, and
SpreadsheetBench. Jev receives task context, execution evidence, and bounded
options or assessment criteria. Its response selects an action or changes how
the workflow proceeds; the host LLM handles the remaining generation.

Delegation can help one host and hurt another. Adding decision points does not
consistently improve performance or reduce host-token use. Workflow controls
are therefore necessary to distinguish the contribution of Jev's judgments
from changes to context, computation, and execution rules.

<p align="center">
  <img src="assets/method-protocol.png" alt="Workflow analysis, decision substitution, and end-to-end evaluation" width="850">
</p>

*Three-stage method diagram cropped from Figure 1's original artwork in the
[paper](https://arxiv.org/abs/2611.39088v1), under CC BY 4.0.
Cropping preserves the original pixels, text, and arrows.
[Original artwork](https://arxiv.org/html/2611.39088v1/jev_method_latex.png).*


## Released code

This is an evaluation-focused extraction from the local SkillOpt workspace.
It includes controllers, baseline environments, Skill prompts, YAML settings,
metrics, and offline tests. Benchmark payloads, experiment trajectories, model
weights, and the SkillOpt training application are not included.

| Workflow | Main single-point settings | Additional settings |
| --- | --- | --- |
| OfficeQA Pro | #3 task interpretation, #7 evidence sufficiency, #8 verification | Selected combinations, protocol and recomputation controls |
| ALFWorld | #2 held-object actions, #3 task classification, #6 search, #7 pickup, #9 recovery | Selected combinations and a full-history host control |
| SpreadsheetBench | #6 workbook inspection, #7 readiness to write, #8 verification | Selected combinations and host verification |

The taxonomy describes ten candidate decision functions. This release does not
implement every function in every workflow. Earlier exploratory configurations
are also retained; see [the configuration map](docs/release_scope.md).

```text
configs/                       Baselines, delegation settings, and controls
ckpt/                          Skill prompts (Markdown, not model weights)
skillopt/envs/*_jev_ctrl/       Workflow-specific decision controllers
skillopt/envs/{officeqa,alfworld,spreadsheetbench}/
                               Base environments, execution, and scoring
skillopt/model/jev_client.py   Jev HTTP client
scripts/                       Evaluation, data preparation, and analysis
data/                          Task identifiers and ALFWorld path manifests
tests/                         Offline controller and metric tests
```

## Installation

Use Python 3.10 or later; Python 3.11 is recommended for ALFWorld dependencies.
Run the commands below from a clone of this repository.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
# For ALFWorld episodes, also install:
pip install -e ".[alfworld]"
```

Set the host API credentials and the Jev key locally:

```bash
cp .env.example .env
# Edit .env, then export its values into this shell:
set -a
source .env
set +a
```

`OPENAI_COMPATIBLE_BASE_URL` and `OPENAI_COMPATIBLE_API_KEY` configure the
OpenAI-compatible host backend. `TYPESAFE_API_KEY` configures Jev. YAML files
select the host model; change it with `--cfg-options model.target=MODEL_ID`.
Use separate credentials or endpoints through the role-specific
`TARGET_OPENAI_COMPATIBLE_*` variables when needed. The Jev model and endpoint
are set by `env.jev_model` and `env.jev_endpoint` in each delegation config.

## Prepare benchmark data

Download the original data separately. See [data/README.md](data/README.md)
for sources, expected layouts, and preparation commands. The release retains
the original task ordering for ALFWorld and SpreadsheetBench.

| Benchmark | Evaluation set | Required local input |
| --- | --- | --- |
| OfficeQA Pro | 133 questions | Pro CSV and parsed Treasury Bulletin documents |
| ALFWorld | 134 unseen tasks | ALFWorld data directory, selected by `ALFWORLD_DATA` |
| SpreadsheetBench | 280 held-out tasks | Verified 400 archive, joined with the released IDs |

## Run evaluation

The examples use the original default host identifier, `gpt-5.4-mini`.
Provider access and model availability are required. Runs call paid model APIs;
the offline tests below do not.

### OfficeQA Pro

```bash
python scripts/eval_only.py \
  --config configs/officeqa_jev_ctrl/point8.yaml \
  --skill ckpt/officeqa_jev_ctrl/gpt5.5_skill_ctrl.md \
  --split valid_unseen \
  --out_root outputs/officeqa_point8
```

For matched #8 controls, substitute `attribution_control.yaml`,
`attribution_code_only.yaml`, `attribution_llm.yaml`, or `attribution_jev.yaml`.
Use `configs/officeqa/pro_eval.yaml` with
`ckpt/officeqa/gpt5.5_skill.md` for the native workflow.

### ALFWorld

```bash
python scripts/eval_only.py \
  --config configs/alfworld_jev_ctrl/combo6_2.yaml \
  --skill ckpt/alfworld_jev_ctrl/gpt5.5_skill_combo6_2.md \
  --split valid_unseen \
  --out_root outputs/alfworld_combo6_2
```

Use `configs/alfworld/pro_eval_fullhist.yaml` with
`ckpt/alfworld/gpt5.5_skill.md` for the full-history host-only control.
The short-history baseline is `configs/alfworld/pro_eval.yaml`.
Individual ALFWorld settings use different Skill files, listed in the
[configuration map](docs/release_scope.md).

### SpreadsheetBench

```bash
python scripts/eval_only.py \
  --config configs/spreadsheet_jev_ctrl/verify8_react_jev.yaml \
  --skill ckpt/spreadsheetbench/gpt5.5_skill.md \
  --split valid_unseen \
  --out_root outputs/spreadsheet_point8
```

Use `configs/spreadsheetbench/pro_eval_react.yaml` for native ReAct, or
`configs/spreadsheet_jev_ctrl/verify8_react_llm.yaml` for host verification.
Generated Python executes locally; use a disposable environment for benchmark
runs. The executor removes API credentials from the generated-code process.

Append `--cfg-options model.target=MODEL_ID env.workers=1` to switch the host
and reduce concurrency. For a small trial, also append `--test_env_num 1`.
`valid_unseen` selects the held-out `test` split in the data loaders.

## Outputs and analysis

Each run writes `results.jsonl`, `eval_summary.json`, and workflow-specific
metrics and traces under its output directory. Reusing an output directory
can resume completed records; use a new directory for a fresh comparison.

The analysis scripts accept run directories and expose their arguments with
`--help`:

```bash
python scripts/summarize_officeqa_jev.py --help
python scripts/summarize_alfworld_jev.py --help
python scripts/analyze_spreadsheet_jev.py --help
```

Read host and Jev token counts separately. A sum of their token counts is not
a monetary cost estimate. Exact paper scores depend on model versions, data,
prompts, and run settings. This extraction is not a frozen snapshot of every
six-host experiment; raw results and per-run launch overrides are excluded.

## Offline tests

```bash
python -m pytest tests -q
```

These tests cover decision routing, combination behavior, error handling,
path resolution, and metrics with local fixtures and mocked model responses.
They do not establish end-to-end benchmark scores.

## Citation

```bibtex
@misc{wu2026jevhelpshurts,
  title         = {When Jev Helps and Hurts: Delegating High-Level Decisions in LLM Agent Workflows},
  author        = {Tongxi Wu and Kai Chen and Yukun Wang and Xinfeng Li and Yanqi Bao and Yang Gao},
  year          = {2026},
  eprint        = {2611.39088},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2611.39088}
}
```

## Acknowledgments and licenses

The evaluation code builds on [SkillOpt](https://github.com/microsoft/SkillOpt).
This project uses the [MIT license](LICENSE). The upstream SkillOpt notice is
retained in [LICENSES/SkillOpt-MIT.txt](LICENSES/SkillOpt-MIT.txt). ALFWorld vendored
code, the paper figure, and benchmark data have separate notices; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
