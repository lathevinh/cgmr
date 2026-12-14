"""Paper numerical core, extracted without changing the retained definitions."""

import csv

import hashlib

import json

import re

import zipfile

from collections import Counter, defaultdict

from pathlib import Path

import numpy as np

from PIL import Image

from .fingerprint_degradation import FloatImage, foreground

from .integrity import PROVENANCE, SEED, file_hash, publish, stable_seed, write_csv, write_json

ARCHIVE_BYTES = 869928818

ARCHIVE_MD5 = "0412227e3a8c99ab9b0022b8aef9912d"

DPI = {
    ("FVC2000", "DB1"): 500, ("FVC2000", "DB2"): 500, ("FVC2000", "DB3"): 500,
    ("FVC2002", "DB1"): 500, ("FVC2002", "DB2"): 569, ("FVC2002", "DB3"): 500,
    ("FVC2004", "DB1"): 500, ("FVC2004", "DB2"): 500, ("FVC2004", "DB3"): 512,
}

EXPECTED = {
    ("FVC2000", "DB1"): (456, 192, 232),
    ("FVC2000", "DB2"): (552, 192, 136),
    ("FVC2000", "DB3"): (432, 216, 232),
    ("FVC2002", "DB1"): (568, 152, 160),
    ("FVC2002", "DB2"): (472, 192, 216),
    ("FVC2002", "DB3"): (568, 128, 184),
}

MANIFEST_FIELDS = [
    "relative_path", "dataset", "db", "set", "finger_id", "impression_id",
    "identity", "sha256", "width", "height", "source_dpi", "condition",
    "leakage_group", "split",
]

ZIP_PATTERN = re.compile(
    r"74034_3_En_4_MOESM1_ESM/(FVC2000|FVC2002|FVC2004)/Dbs/"
    r"Db([123])_([ab])/(\d+)_(\d+)\.tif", re.IGNORECASE
)

Row = dict[str, str]

def normalize(path: Path, dpi: int) -> FloatImage:
    with Image.open(path) as source:
        image = source.convert("L")
        if dpi != 500:
            size = tuple(max(1, round(length * 500 / dpi)) for length in image.size)
            image = image.resize(size, Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.float32) / 255

def read_manifest(path: Path) -> list[Row]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))

def assign_splits(rows: list[Row]) -> None:
    identities = {row["identity"] for row in rows}
    parents = {identity: identity for identity in identities}

    def find(identity: str) -> str:
        while parents[identity] != identity:
            parents[identity] = parents[parents[identity]]
            identity = parents[identity]
        return identity

    by_hash: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        by_hash[row["sha256"]].add(row["identity"])
    for sha in sorted(by_hash):
        members = sorted(by_hash[sha])
        for member in members[1:]:
            a, b = find(members[0]), find(member)
            parents[max(a, b)] = min(a, b)
    external_groups = {
        find(row["identity"]) for row in rows if row["dataset"] == "FVC2004"
    }
    for row in rows:
        group = find(row["identity"])
        row["leakage_group"] = group
        if row["dataset"] == "FVC2004":
            split = "test_external"
        elif group in external_groups:
            split = "quarantine_external_overlap"
        else:
            h = stable_seed(f"{SEED}:{group}")
            split = (
                "train" if h < int(0.6 * 2**64)
                else "validation" if h < int(0.8 * 2**64)
                else "test_synthetic"
            )
        row["split"] = split

def verify_splits(rows: list[Row]) -> None:
    for key in ("identity", "sha256", "leakage_group"):
        assignments: dict[str, set[str]] = defaultdict(set)
        for row in rows:
            if row["split"] != "quarantine_external_overlap":
                assignments[row[key]].add(row["split"])
        if any(len(splits) != 1 for splits in assignments.values()):
            raise ValueError(f"Leakage detected by {key}")
    for (dataset, db), counts in EXPECTED.items():
        for split, expected in zip(("train", "validation", "test_synthetic"), counts):
            selected = [
                row for row in rows
                if (row["dataset"], row["db"], row["split"]) == (dataset, db, split)
            ]
            if len(selected) != expected or len({r["identity"] for r in selected}) != expected // 8:
                raise ValueError(f"Split count differs: {dataset}/{db}/{split}: {len(selected)} != {expected}")
    for db in ("DB1", "DB2", "DB3"):
        external = [r for r in rows if r["dataset"] == "FVC2004" and r["db"] == db]
        if len(external) != 880 or any(r["split"] != "test_external" for r in external):
            raise ValueError(f"External population differs: {db}")

def audit(archive: Path, data_root: Path, output: Path, protocol_path: Path) -> None:
    if archive.stat().st_size != ARCHIVE_BYTES:
        raise ValueError("Archive size mismatch.")
    if file_hash(archive, "md5") != ARCHIVE_MD5:
        raise ValueError("Archive legacy MD5 mismatch.")
    archive_sha = file_hash(archive)
    rows: list[Row] = []
    seen: set[str] = set()
    with zipfile.ZipFile(archive) as zipped:
        for entry in zipped.infolist():
            match = ZIP_PATTERN.fullmatch(entry.filename)
            if match is None:
                continue
            dataset, db_number, set_name, finger_text, impression_text = match.groups()
            dataset, set_name = dataset.upper(), set_name.upper()
            db = f"DB{db_number}"
            finger, impression = int(finger_text), int(impression_text)
            if not (1 <= finger <= 110 and 1 <= impression <= 8):
                raise ValueError(f"Invalid image metadata: {entry.filename}")
            if (set_name == "A") != (finger <= 100):
                raise ValueError(f"A/B metadata mismatch: {entry.filename}")
            relative = f"{dataset}/{db}_{set_name}/{finger}_{impression}.tif"
            if relative in seen:
                raise ValueError(f"Duplicate canonical path: {relative}")
            seen.add(relative)
            payload = zipped.read(entry)
            target = data_root / relative
            publish(target, payload)
            with Image.open(target) as image:
                image.load()
                width, height = image.size
            rows.append({
                "relative_path": relative, "dataset": dataset, "db": db,
                "set": set_name, "finger_id": str(finger),
                "impression_id": str(impression),
                "identity": f"{dataset}_{db}_{finger:03d}",
                "sha256": hashlib.sha256(payload).hexdigest(),
                "width": str(width), "height": str(height),
                "source_dpi": str(DPI[(dataset, db)]), "condition": "unknown",
                "leakage_group": "", "split": "",
            })
    if len(rows) != 7920:
        raise ValueError(f"Expected 7920 selected images, found {len(rows)}.")
    expected_paths = {
        f"{year}/DB{db}_{'A' if finger <= 100 else 'B'}/{finger}_{impression}.tif"
        for year in ("FVC2000", "FVC2002", "FVC2004")
        for db in (1, 2, 3) for finger in range(1, 111) for impression in range(1, 9)
    }
    if seen != expected_paths:
        raise ValueError("Canonical image population differs.")
    rows.sort(key=lambda r: (r["dataset"], r["db"], int(r["finger_id"]), int(r["impression_id"])))
    assign_splits(rows)
    verify_splits(rows)
    write_csv(output / "manifest.csv", MANIFEST_FIELDS, rows)
    write_csv(output / "manifest_splits.csv", MANIFEST_FIELDS, rows)
    counts = Counter((r["dataset"], r["db"], r["split"]) for r in rows)
    count_rows = []
    for (dataset, db, split), count in sorted(counts.items()):
        fingers = {r["identity"] for r in rows if (r["dataset"], r["db"], r["split"]) == (dataset, db, split)}
        count_rows.append(dict(dataset=dataset, db=db, split=split, images=count, fingers=len(fingers)))
    write_csv(output / "split_counts.csv", ["dataset", "db", "split", "images", "fingers"], count_rows)
    groups: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        groups[row["sha256"]].append(row)
    duplicates = [
        {"sha256": sha, "relative_path": row["relative_path"],
         "identity": row["identity"], "split": row["split"]}
        for sha, members in sorted(groups.items()) if len(members) > 1
        for row in members
    ]
    write_csv(output / "duplicate_review.csv", ["sha256", "relative_path", "identity", "split"], duplicates)
    write_json(output / "protocol.json", {
        "version": "fvc_split_v1-regenerated-v1", "provenance": PROVENANCE,
        "seed": SEED, "archive_sha256": archive_sha, "archive_md5": ARCHIVE_MD5,
        "archive_bytes": ARCHIVE_BYTES, "images": len(rows),
        "manifest_sha256": file_hash(output / "manifest.csv"),
        "specification_sha256": file_hash(protocol_path),
        "legacy_manifest_byte_equivalence": "not_established_new_csv_schema",
        "legacy_individual_image_manifest": "not_supplied",
        "excluded": ["DB4", "non-image archive contents"],
    })
    print(json.dumps({"images": len(rows), "duplicate_rows": len(duplicates), "archive_sha256": archive_sha}))

def prepare(data_root: Path, output: Path) -> None:
    rows = read_manifest(output / "manifest.csv")
    verify_splits(rows)
    log: list[dict[str, object]] = []
    train: list[Row] = []
    seen: set[str] = set()
    for row in sorted(rows, key=lambda r: r["relative_path"]):
        if row["split"] != "train":
            continue
        path = data_root / row["relative_path"]
        if file_hash(path) != row["sha256"]:
            raise ValueError(f"Source hash mismatch: {row['relative_path']}")
        if row["sha256"] in seen:
            reason = "exact_duplicate"
        else:
            seen.add(row["sha256"])
            x = normalize(path, int(row["source_dpi"]))
            try:
                foreground(x)
            except ValueError as error:
                reason = f"foreground_invalid: {error}"
            else:
                train.append(row)
                reason = "selected"
        log.append({"relative_path": row["relative_path"], "sha256": row["sha256"], "status": reason})
    if len(train) != 3047:
        raise ValueError(f"Expected 3047 eligible sources, found {len(train)}.")
    selector: list[Row] = []
    for dataset, db in sorted(EXPECTED):
        candidates = [
            row for row in rows
            if (row["dataset"], row["db"], row["split"]) == (dataset, db, "validation")
        ]
        candidates.sort(key=lambda r: hashlib.sha256(
            f"{SEED}|validation_selection|{r['relative_path']}".encode("utf-8")
        ).hexdigest())
        selector.extend(candidates[:12])
    selector.sort(key=lambda r: r["relative_path"])
    if len(selector) != 72:
        raise ValueError("Selector must contain exactly 72 sources.")
    for row in selector:
        path = data_root / row["relative_path"]
        if file_hash(path) != row["sha256"]:
            raise ValueError(f"Selector source hash mismatch: {row['relative_path']}")
        foreground(normalize(path, int(row["source_dpi"])))
    write_csv(output / "train_sources.csv", MANIFEST_FIELDS, train)
    write_csv(output / "validation_sources.csv", MANIFEST_FIELDS, selector)
    write_csv(output / "source_selection_log.csv", ["relative_path", "sha256", "status"], log)
    write_json(output / "selection_receipt.json", {
        "provenance": PROVENANCE, "train_sources": len(train),
        "selector_sources": len(selector), "selector_cases": len(selector) * 10,
        "train_sources_sha256": file_hash(output / "train_sources.csv"),
        "validation_sources_sha256": file_hash(output / "validation_sources.csv"),
        "frozen_legacy_lists_compared": False,
    })
    print(json.dumps({"train_sources": len(train), "selector_sources": len(selector)}))
