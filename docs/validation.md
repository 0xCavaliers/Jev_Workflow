# Release validation

Checked on 2026-12-02 in a fresh temporary Python 3.11.16 environment.

| Check | Result |
| --- | --- |
| Editable package installation | Passed |
| `python -m pytest tests -q` | 135 passed, 3 subtests passed |
| Evaluation CLI and five data/analysis CLIs | `--help` completed successfully |
| Configuration inheritance and Skill references | All 42 YAML files passed |
| Local Markdown links | All targets present |
| OfficeQA preparation using the local upstream CSV | 133 test items |
| Spreadsheet preparation using the local verified archive | 80 train / 40 validation / 280 test |
| Credential-shaped values and original machine paths | No matches in release text files |

The tests used mocked model responses and temporary workbook fixtures. Data
preparation ran in temporary directories, without adding benchmark payloads to
the release. Three adapter classes were also constructed from the README's
example configurations. No paid API calls or full benchmark evaluations ran.
The ALFWorld optional runtime was not installed in the fresh test environment;
full game initialization and episode execution were not validated there.

Key packages in this check were pytest 9.2.0, PyYAML 6.0.4, openai 3.62.2,
openpyxl 3.1.5, numpy 2.4.6, httpx 0.29.0, and azure-identity 1.27.1.
These describe the release check, not the original paper's dependency versions.

A spreadsheet test fixture was adjusted to recognize the equivalent empty XML
value encodings `<v></v>`, `<v/>`, and `<v />`. Production scoring code was
unchanged. Missing shared evaluation types were included during extraction.

Pattern scanning is a packaging check, not proof that every possible secret
format is detectable. The release excludes `.env`, raw logs, experiment traces,
downloaded benchmark payloads, and nested Git histories by construction.
