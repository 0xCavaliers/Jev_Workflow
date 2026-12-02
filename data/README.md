# Benchmark preparation

Download data from the original distributors. This repository includes task IDs
and ALFWorld relative game paths, without question answers, workbooks, or document
corpora. Preparation commands below run from the repository root.

## OfficeQA Pro

Source: [Databricks OfficeQA](https://huggingface.co/datasets/databricks/officeqa).
Follow its access terms and download `officeqa_pro.csv` plus the parsed Treasury
Bulletin corpus. Keep answer keys for evaluation only.

```bash
python scripts/materialize_officeqa_pro.py \
  --source /absolute/path/to/officeqa_pro.csv
export OFFICEQA_DOCS_DIR=/absolute/path/to/treasury_bulletins_parsed
```

The script verifies 133 unique question IDs and writes
`data/officeqa_pro_split/{train,val,test}/items.json`, with all questions in
`test`. Document lookup supports parsed JSON source pages. The default config
uses offline search and oracle source references from the benchmark.

## ALFWorld

Source: [ALFWorld](https://github.com/alfworld/alfworld).
Install the optional ALFWorld dependencies and acquire its data using the
upstream instructions. Point `ALFWORLD_DATA` at the directory containing:

```text
json_2.1.1/train/
json_2.1.1/valid_seen/
json_2.1.1/valid_unseen/
logic/alfred.pddl
logic/alfred.twl2
```

```bash
export ALFWORLD_DATA=/absolute/path/to/ALFWorld
```

The included `alfworld_path_split` files use relative game paths. They preserve
the existing train/validation/test assignments; the paper evaluation uses only
the 134 entries in `test/items.json`.

## SpreadsheetBench

Source: [SpreadsheetBench](https://github.com/RUCKBReasoning/SpreadsheetBench).
Obtain `spreadsheetbench_verified_400.tar.gz` from the benchmark distributor.
This release uses the verified 400 subset, with its existing held-out IDs.

```bash
python scripts/materialize_spreadsheetbench.py \
  --archive /absolute/path/to/spreadsheetbench_verified_400.tar.gz
```

The script extracts the archive into `data/`, joins the released IDs to
`dataset.json`, checks workbook locations, and writes
`data/spreadsheetbench_split/{train,val,test}/items.json`. The retained ID
manifests contain 80 training, 40 validation, and 280 test tasks. Evaluation
commands in the main README select only the test tasks.

An existing upstream filename-pair repair is retained: where a task has exactly
one numbered initial workbook and one golden workbook, it adds a correctly
paired golden filename without replacing the original. Golden workbooks are
used for scoring, not as input to the delegation decisions.
