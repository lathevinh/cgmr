"""Paper numerical core, extracted without changing the retained definitions."""

from pathlib import Path

from .data import read_manifest

from .integrity import file_hash, write_csv, write_json

PAIR_FIELDS = [
    "pair_id", "dataset", "db", "label", "probe_identity", "gallery_identity",
    "probe_path", "gallery_path",
]

def make_pairs(rows: list[dict], split: str, probes: set[str] | None = None) -> list[dict]:
    selected = [r for r in rows if r["split"] == split]
    result = []
    for dataset, db in sorted({(r["dataset"], r["db"]) for r in selected}):
        population = [r for r in selected if (r["dataset"], r["db"]) == (dataset, db)]
        galleries = sorted(
            [r for r in population if int(r["impression_id"]) == 1],
            key=lambda r: r["relative_path"],
        )
        query = sorted(
            [r for r in population if int(r["impression_id"]) >= 2
             and (probes is None or r["relative_path"] in probes)],
            key=lambda r: r["relative_path"],
        )
        for probe in query:
            for gallery in galleries:
                result.append({
                    "pair_id": f"{probe['relative_path']}->{gallery['relative_path']}",
                    "dataset": dataset, "db": db,
                    "label": int(probe["identity"] == gallery["identity"]),
                    "probe_identity": probe["identity"], "gallery_identity": gallery["identity"],
                    "probe_path": probe["relative_path"], "gallery_path": gallery["relative_path"],
                })
    return result

def freeze_pairs(preparation: Path, output: Path) -> None:
    rows = read_manifest(preparation / "manifest.csv")
    expected = {
        "validation": (938, 20580, 134, 938),
        "test_synthetic": (1015, 24388, 145, 1015),
        "test_external": (2310, 251790, 330, 2310),
    }
    receipt = {}
    for split, counts in expected.items():
        pairs = make_pairs(rows, split)
        actual = (
            sum(p["label"] for p in pairs), sum(1-p["label"] for p in pairs),
            len({p["gallery_path"] for p in pairs}), len({p["probe_path"] for p in pairs}),
        )
        if actual != counts:
            raise ValueError(f"Pair population mismatch: {split}: {actual} != {counts}")
        path = output / f"{split}.csv"
        write_csv(path, PAIR_FIELDS, pairs)
        receipt[split] = {
            "genuine": actual[0], "impostor": actual[1], "galleries": actual[2],
            "probes": actual[3], "pairs": len(pairs), "sha256": file_hash(path),
        }
    write_json(output / "pair_lock.json", receipt)
