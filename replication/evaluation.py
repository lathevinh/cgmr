"""Paper numerical core, extracted without changing the retained definitions."""

from pathlib import Path

import numpy as np

from .data import read_manifest

from .pairs import PAIR_FIELDS

SCORE_FIELDS = [*PAIR_FIELDS, "matchable", "score", "failure_reason"]

def arrays_by_db(scores_path: Path) -> tuple[list[dict], list[list[str]]]:
    rows = read_manifest(scores_path)
    databases = sorted({(r["dataset"], r["db"]) for r in rows})
    result, finger_populations = [], []
    for dataset, db in databases:
        group = [r for r in rows if (r["dataset"], r["db"]) == (dataset, db)]
        fingers = sorted({r["gallery_identity"] for r in group})
        index = {identity: i for i, identity in enumerate(fingers)}
        for row in group:
            if row["probe_identity"] not in index:
                raise ValueError("Probe identity absent from original gallery population.")
        result.append({
            "dataset": dataset, "db": db,
            "labels": np.array([int(r["label"]) for r in group]),
            "scores": np.array([int(r["score"]) if r["score"] else -1 for r in group]),
            "matchable": np.array([r["matchable"] == "True" for r in group]),
            "probe_index": np.array([index[r["probe_identity"]] for r in group]),
            "gallery_index": np.array([index[r["gallery_identity"]] for r in group]),
        })
        finger_populations.append(fingers)
    return result, finger_populations
