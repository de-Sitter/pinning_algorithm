#!/usr/bin/env python3
"""Validate or rebuild the portable five-system release-data index."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
from typing import Iterable


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = REPOSITORY_ROOT / "data" / "main5_lambda0"
MANIFEST_FIELDS = (
    "schema_version",
    "relative_path",
    "artifact_role",
    "System",
    "system_slug",
    "row_count",
    "column_count",
    "sha256",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def csv_shape(path: Path) -> tuple[int, int]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = sum(1 for _ in reader)
    return rows, len(header)


def load_manifest(data_root: Path) -> list[dict[str, str]]:
    with (data_root / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != MANIFEST_FIELDS:
            raise RuntimeError("Unexpected release-data manifest header.")
        return list(reader)


def resolve_data_path(data_root: Path, relative_path: str) -> Path:
    path = (data_root / relative_path).resolve()
    root = data_root.resolve()
    if path != root and root not in path.parents:
        raise RuntimeError(f"Manifest path escapes data root: {relative_path}")
    return path


def indexed_csv_paths(records: Iterable[dict[str, str]]) -> set[str]:
    return {record["relative_path"] for record in records}


def actual_csv_paths(data_root: Path) -> set[str]:
    return {
        str(path.relative_to(data_root))
        for path in data_root.rglob("*.csv")
        if path.name != "manifest.csv"
    }


def refresh_records(
    data_root: Path, records: list[dict[str, str]]
) -> list[dict[str, str]]:
    if indexed_csv_paths(records) != actual_csv_paths(data_root):
        raise RuntimeError("Manifest and packaged data CSV inventory differ.")
    refreshed: list[dict[str, str]] = []
    for record in records:
        path = resolve_data_path(data_root, record["relative_path"])
        rows, columns = csv_shape(path)
        updated = dict(record)
        updated["row_count"] = str(rows)
        updated["column_count"] = str(columns)
        updated["sha256"] = sha256(path)
        refreshed.append(updated)
    return refreshed


def write_manifest(data_root: Path, records: list[dict[str, str]]) -> None:
    with (data_root / "manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def packaged_paths(data_root: Path) -> list[Path]:
    checksum_path = data_root / "final_checksums.sha256"
    return sorted(
        path for path in data_root.rglob("*") if path.is_file() and path != checksum_path
    )


def expected_checksum_lines(data_root: Path) -> list[str]:
    return [
        f"{sha256(path)}  {path.relative_to(data_root)}\n"
        for path in packaged_paths(data_root)
    ]


def write_checksums(data_root: Path) -> None:
    (data_root / "final_checksums.sha256").write_text(
        "".join(expected_checksum_lines(data_root)), encoding="utf-8"
    )


def validate(data_root: Path) -> tuple[int, int]:
    records = load_manifest(data_root)
    current = refresh_records(data_root, records)
    for saved, observed in zip(records, current):
        for field in ("row_count", "column_count", "sha256"):
            if saved[field] != observed[field]:
                raise RuntimeError(
                    f"{saved['relative_path']}: stale manifest field {field}."
                )
    checksum_path = data_root / "final_checksums.sha256"
    if checksum_path.read_text(encoding="utf-8").splitlines(keepends=True) != (
        expected_checksum_lines(data_root)
    ):
        raise RuntimeError("Release-data checksum file is stale or incomplete.")
    return len(records), len(packaged_paths(data_root))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--write",
        action="store_true",
        help="Refresh manifest dimensions/digests and the package checksum file.",
    )
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    if args.write:
        write_manifest(data_root, refresh_records(data_root, load_manifest(data_root)))
        write_checksums(data_root)
    records, files = validate(data_root)
    print(f"release data valid: {records} CSV records, {files} checksummed files")


if __name__ == "__main__":
    main()
