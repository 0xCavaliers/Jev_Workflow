"""Materialize released SpreadsheetBench IDs from a locally downloaded archive."""
from __future__ import annotations
import argparse
import json
import shutil
import tarfile
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
SPLITS = ("train", "val", "test")

def _read_json(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)

def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

def _manifest_items(name: str) -> dict[str, list[dict]]:
    root = PROJECT_ROOT / "data" / name
    return {
        split: _read_json(root / split / "items.json")
        for split in SPLITS
    }

def _write_manifest(output_dir: Path, source_manifest: str, counts: dict[str, int], fields: list[str]) -> None:
    _write_json(
        output_dir / "split_manifest.json",
        {
            "source_manifest_dir": f"data/{source_manifest}",
            "counts": counts,
            "item_fields": fields,
            "materialized_by": "scripts/materialize_spreadsheetbench.py",
        },
    )

def _safe_extract_spreadsheet_archive(archive: Path, destination: Path) -> Path:
    target = destination / "spreadsheetbench_verified_400"
    if (target / "dataset.json").is_file() and (target / "spreadsheet").is_dir():
        return target

    destination.mkdir(parents=True, exist_ok=True)
    destination_resolved = destination.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            member_path = (destination / member.name).resolve()
            if destination_resolved not in member_path.parents and member_path != destination_resolved:
                raise ValueError(f"Unsafe archive path: {member.name}")
            if member.issym() or member.islnk():
                raise ValueError(f"Archive links are not allowed: {member.name}")
        tar.extractall(destination, members=members)
    return target

def materialize_spreadsheetbench() -> dict[str, int]:
    archive = ARCHIVE
    if not archive.is_file():
        raise FileNotFoundError(archive)
    data_root = _safe_extract_spreadsheet_archive(archive, PROJECT_ROOT / "data")
    rows = _read_json(data_root / "dataset.json")
    by_id = {str(item["id"]): item for item in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate SpreadsheetBench IDs")

    manifests = _manifest_items("spreadsheetbench_id_split")
    output_dir = PROJECT_ROOT / "data" / "spreadsheetbench_split"
    counts = {}
    fields: list[str] = []
    for split, manifest_rows in manifests.items():
        missing = [str(item["id"]) for item in manifest_rows if str(item["id"]) not in by_id]
        if missing:
            raise RuntimeError(f"SpreadsheetBench {split} is missing IDs: {missing[:5]}")
        materialized = [by_id[str(item["id"])] for item in manifest_rows]
        for item in materialized:
            task_dir = data_root / str(item["spreadsheet_path"])
            if not task_dir.is_dir() or not list(task_dir.glob("*.xlsx")):
                raise RuntimeError(f"Missing SpreadsheetBench workbooks for {item['id']}")
            # Verified 400 contains at least one upstream filename typo
            # (task 42930 has 1_42930_init.xlsx + 1_43930_golden.xlsx).  When a
            # directory has exactly one numbered init and one numbered golden,
            # preserve the source and add the correctly paired golden filename.
            init_files = sorted(task_dir.glob("*_init.xlsx"))
            golden_files = sorted(task_dir.glob("*_golden.xlsx"))
            if len(init_files) == 1 and len(golden_files) == 1:
                expected_golden = init_files[0].with_name(
                    init_files[0].name.replace("_init.xlsx", "_golden.xlsx")
                )
                if not expected_golden.exists():
                    shutil.copy2(golden_files[0], expected_golden)
        _write_json(output_dir / split / "items.json", materialized)
        counts[split] = len(materialized)
        if materialized and not fields:
            fields = list(materialized[0])
    _write_manifest(output_dir, "spreadsheetbench_id_split", counts, fields)
    return counts

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    ARCHIVE = parser.parse_args().archive.resolve()
    print(json.dumps(materialize_spreadsheetbench(), indent=2))
