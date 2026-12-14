"""Paper numerical core, extracted without changing the retained definitions."""

import json

import os

from pathlib import Path

def replace_json(path: Path, value: object) -> None:
    payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    temporary = path.with_name(path.name+".part")
    with temporary.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
