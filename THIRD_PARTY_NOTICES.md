# Third-party material

The evaluation framework, model backends, base environments, and shared utilities
were extracted from the local SkillOpt checkout. The original MIT license and
Microsoft copyright notice are preserved in
[LICENSES/SkillOpt-MIT.txt](LICENSES/SkillOpt-MIT.txt). The project license
created with the GitHub repository is retained in [LICENSE](LICENSE).
Upstream: <https://github.com/microsoft/SkillOpt>.

Files in `skillopt/envs/alfworld/vendor/` identify SkillRL as their source and
describe their local modifications in source headers. Those headers label the
code Apache-2.0; the currently available SkillRL repository publishes an MIT
license. Both texts are retained in `LICENSES/`, and the existing source headers
are preserved, together with the upstream `Notice.txt` copyright notice.
The local vendor README references the legacy URL
<https://github.com/NTU-LANTERN/SkillRL>. The currently accessible repository
used for the accompanying license and notice texts is
<https://github.com/aiming-lab/SkillRL>.
The exact upstream revision of these vendored files is not recorded in the local
checkout; the two license texts do not resolve that historical provenance gap.

`assets/method-protocol.png` is the three-stage method panel cropped from
Figure 1 artwork by Tongxi Wu et al., *When Jev Helps and Hurts: Delegating
High-Level Decisions in LLM Agent Workflows*,
[arXiv:2611.39088v1](https://arxiv.org/abs/2611.39088v1), 2026.
It is distributed under the paper's
[CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/).
Source: <https://arxiv.org/html/2611.39088v1/jev_method_latex.png>.
Only rectangular cropping was applied; retained pixels, labels, and arrows
are unchanged. The crop rectangle in the 992 × 1404 source image starts
at left 26, top 420, with width 720 and height 270 pixels (zero-based, top-left origin).

Benchmark payloads, source documents, and workbooks are not redistributed here.
The included split manifests identify tasks and retain their local ordering.
Acquire each benchmark from its original distributor and follow its terms.
OfficeQA and SpreadsheetBench dataset cards identify CC BY-SA 4.0 for their data;
that data license is separate from the code license.
