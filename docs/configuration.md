# Configuration guide

Run evaluations from the repository root with `scripts/eval_only.py`.
Choose a configuration and its corresponding Skill prompt from the tables below.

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

`configs/officeqa/pro_eval.yaml` with `ckpt/officeqa/gpt5.5_skill.md` is the
native baseline. The attribution configurations compare the evidence protocol,
code recomputation, host verification, and Jev verification.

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
