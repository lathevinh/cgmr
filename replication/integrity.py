"""Paper numerical core, extracted without changing the retained definitions."""

import csv

import hashlib

import io

import json

import os

from pathlib import Path

from typing import Iterable, Mapping

PROVENANCE = "regenerated_protocol"

SEED = 20261110

def file_hash(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def stable_seed(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")

def publish(path: Path, payload: bytes) -> None:
    """Keep already-published artifacts immutable, allowing identical replays."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Artifact differs: {path}. Use a new run root.")
        return
    temporary = path.with_name(path.name + ".part")
    with temporary.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)

def write_json(path: Path, value: object) -> None:
    publish(
        path,
        (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode(),
    )

def write_csv(
    path: Path, fields: list[str], rows: Iterable[Mapping[str, object]]
) -> None:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    publish(path, stream.getvalue().encode("utf-8"))
