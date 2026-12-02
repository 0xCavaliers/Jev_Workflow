# Release scope and configuration map

This repository packages selected code from the local `SkillOpt` directory.
Source hashes and packaging edits are recorded in `SOURCE_MANIFEST.json`.
The existing Python import name, `skillopt`, is retained to minimize changes.
Do not install this extraction alongside a different SkillOpt checkout in the
same Python environment.

## OfficeQA Pro

All controller configurations use
`ckpt/officeqa_jev_ctrl/gpt5.5_skill_ctrl.md`.

| Configuration in `configs/officeqa_jev_ctrl/` | Setting |
| --- | --- |
| `point3.yaml` | Task interpretation |
| `point7.yaml` | Evidence sufficiency |
| `point8.yaml` | Result verification with code recomputation |
| `combo3_8.yaml`, `combo7_8.yaml`, `combo7_6_8.yaml` | Selected combinations |
| `attribution_control.yaml` | Protocol-only control |
| `attribution_code_only.yaml` | Code recomputation without verification |
| `attribution_llm.yaml` | Code plus host-LLM verification |
| `attribution_jev.yaml` | Code plus Jev verification |
| `no_jev.yaml` | Earlier protocol baseline |
| `point6.yaml`, `point9.yaml`, `point10.yaml`, `default.yaml` | Additional exploratory settings |

`configs/officeqa/pro_eval.yaml` with `ckpt/officeqa/gpt5.5_skill.md` is the
native baseline. Do not interpret `no_jev.yaml` as equivalent to the native
workflow. Model overrides and exact run-specific controls matter for comparisons.

## ALFWorld

Configurations below are in `configs/alfworld_jev_ctrl/`. Skill paths are relative
to `ckpt/alfworld_jev_ctrl/`, except the task-type baseline Skill.

| Configuration | Decision points | Skill filename |
| --- | --- | --- |
| `default.yaml` | #6 | `gpt5.5_skill_search6_v2.md` |
| `hold2.yaml` | #2 | `gpt5.5_skill_hold2.md` |
| `tasktype3.yaml` | #3 | `../alfworld/gpt5.5_skill.md` |
| `pickup7.yaml` | #7 | `gpt5.5_skill_pickup7.md` |
| `fail9.yaml` | #9 | `gpt5.5_skill_fail9.md` |
| `combo6_2.yaml` | #6 + #2 | `gpt5.5_skill_combo6_2.md` |
| `combo6_7.yaml` | #6 + #7 | `gpt5.5_skill_combo6_7.md` |
| `combo6_2_9.yaml` | #6 + #2 + #9 | `gpt5.5_skill_combo6_2_9.md` |

The native and full-history host baselines are `configs/alfworld/pro_eval.yaml`
and `configs/alfworld/pro_eval_fullhist.yaml`, both with
`ckpt/alfworld/gpt5.5_skill.md`. Jev's default history is the full episode;
the native host baseline defaults to two steps. Use the full-history control
when assessing the effect of additional history.

## SpreadsheetBench

Use `ckpt/spreadsheetbench/gpt5.5_skill.md` for the following ReAct settings.
Controller configurations are in `configs/spreadsheet_jev_ctrl/`.

| Configuration | Setting |
| --- | --- |
| `../spreadsheetbench/pro_eval_react.yaml` | Native ReAct |
| `probe6_jev.yaml` | #6 workbook inspection |
| `sufficiency7_jev.yaml` | #7 readiness to write code |
| `verify8_react_jev.yaml` | #8 Jev verification |
| `verify8_react_llm.yaml` | #8 host verification |
| `combo6_8_react.yaml`, `combo7_8_react.yaml` | Selected combinations |

The `gate8_*` and `interpret3_jev.yaml` files retain earlier code-generation
experiments. They are not substitutes for the ReAct settings above.

## Packaging changes

- Restricted the evaluation environment registry to the six released adapters.
- Replaced an internal OfficeQA search URL with localhost. The supplied paper
  configs use offline search.
- Extracted the existing spreadsheet preparation functions into a dedicated
  script with an explicit `--archive` argument, without unrelated dataset imports.
- Added evaluation-only package metadata, documentation, environment template,
  license notices, and the original paper figure.
- Made a spreadsheet test fixture accept both empty XML value encodings emitted
  by openpyxl. Production scoring behavior is unchanged.

The shared base adapter still contains optional training-oriented methods.
The training engine, reflection application, optimizer, Sleep plugin, web UI,
and their command-line entry points are outside this release.

## Exclusions

Other benchmarks (DEER, LiveDRBench, BrowseComp, SWE-bench, DocVQA, SearchQA,
LiveMathematicianBench, and unrelated environments), dated experiment directories,
raw conversations, caches, local environments, credentials, and downloaded data
are excluded. Historical result summaries embedded in internal READMEs were
also excluded to avoid presenting preliminary runs as paper results.

This is a usable code extraction, not a complete archival reproduction bundle.
It does not include per-host launch snapshots, raw paper runs, or a dependency
lockfile from the original experiments. Run settings and provider model versions
must be recorded for new experiments.
