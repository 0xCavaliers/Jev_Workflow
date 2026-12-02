#!/usr/bin/env python3
"""Materialize all OfficeQA Pro rows as a held-out SkillOpt test split."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    workspace_root = project_root.parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=workspace_root / "OfficeQA-Pro" / "officeqa_pro.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "data" / "officeqa_pro_split",
    )
    parser.add_argument("--expected-count", type=int, default=133)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output_dir = args.output_dir.resolve()

    with source.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    required = {"uid", "question", "answer", "source_docs", "source_files", "difficulty"}
    fields = set(rows[0]) if rows else set()
    missing = sorted(required - fields)
    if missing:
        raise ValueError(f"Missing required CSV columns: {missing}")
    if len(rows) != args.expected_count:
        raise ValueError(f"Expected {args.expected_count} rows, found {len(rows)}")

    uids = [row["uid"].strip() for row in rows]
    if any(not uid for uid in uids) or len(set(uids)) != len(uids):
        raise ValueError("OfficeQA Pro UIDs must be non-empty and unique")

    splits = {"train": [], "val": [], "test": rows}
    for split, items in splits.items():
        split_dir = output_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        (split_dir / "items.json").write_text(
            json.dumps(items, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    manifest = {
        "benchmark": "OfficeQA Pro",
        "source_file": str(source),
        "evaluation_only": True,
        "counts": {name: len(items) for name, items in splits.items()},
        "notes": [
            "All 133 OfficeQA Pro questions are placed in test.",
            "Train and validation are intentionally empty; this split is for eval_only.py.",
        ],
    }
    (output_dir / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Materialized {len(rows)} OfficeQA Pro questions at {output_dir}")


if __name__ == "__main__":
    main()
