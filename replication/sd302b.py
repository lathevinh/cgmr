"""Paper numerical core, extracted without changing the retained definitions."""

import csv

import hashlib

import io

import re

import time

from concurrent.futures import ThreadPoolExecutor

from pathlib import Path

from zipfile import ZipFile

import numpy as np

from PIL import Image

from .checkpoint import replace_json

from .data import read_manifest

from .integrity import publish, write_csv, write_json

from .minutiae_experiment import receipt, verify_receipt

from .nbis import NBIS

from .sd302 import METHODS, analyze, histogram_metrics

ARCHIVE_SHA256 = "0e90c09665bd7537594f9d11d726a4ef2d89b311d2ed37fb8c284a9903070fcd"

TRACKS = ("plain",)

TARGET_FARS = (0.0001, 0.001)

GROUPS = {"U": ("roll", 2000), "R": ("slap-segmented", 920), "S": ("slap-segmented", 1080)}

FIELDS = ["record", "subject", "device", "source_finger", "finger", "correction",
          "member", "image_sha256", "path", "plain_path"]

def build_cohort(galleries: list[dict], queries: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    gallery_keys = [(row["subject"], int(row["finger"])) for row in galleries]
    gallery_key_set = set(gallery_keys)
    query_keys = [(row["subject"], int(row["finger"])) for row in queries]
    if len(set(gallery_keys)) != len(gallery_keys) or len(set(query_keys)) != len(query_keys):
        raise ValueError("Duplicate participant/finger key in the U or R/S cohort.")
    if any(key not in gallery_key_set for key in query_keys):
        raise ValueError("A plain query has no U gallery mate.")
    probes, exclusions = [], []
    for original in queries:
        row = dict(original)
        finger = int(row["finger"])
        if row["device"] == "S" and row["subject"] in ("00002534", "00002561") and finger in (1, 6):
            exclusions.append({"record": row["record"], "reason": "unconfirmed_S_thumb_swap"})
            continue
        if row["device"] == "R" and row["subject"] == "00002420" and finger in (1, 6):
            row["finger"] = 7 - finger
            row["correction"] = "confirmed_R_thumb_swap"
        probes.append(row)
    corrected_keys = [(row["subject"], int(row["finger"])) for row in probes]
    if (not probes or not galleries or len(set(corrected_keys)) != len(corrected_keys)
            or any(key not in gallery_key_set for key in corrected_keys)):
        raise ValueError("Invalid or uncovered cohort after errata handling.")
    return sorted(probes, key=lambda row: row["record"]), sorted(galleries, key=lambda row: row["record"]), exclusions

def prepare(data: Path, work: Path) -> tuple[list[dict], list[dict]]:
    destination = work / "preparation"
    if (destination / "completion.json").exists():
        verify_receipt(destination / "completion.json")
        return read_manifest(destination / "probes.csv"), read_manifest(destination / "gallery.csv")
    records = {}
    with ZipFile(data / "sd302b.zip") as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Duplicate ZIP member names.")
        for device, (capture, expected_count) in GROUPS.items():
            prefix = f"images/baseline/{device}/500/{capture}"
            members = sorted(name for name in names if name.startswith(f"{prefix}/png/") and name.endswith(".png"))
            checksum_member = f"{prefix}/checksum_{device}_500_{capture}_png.csv"
            checksums = list(csv.DictReader(io.StringIO(archive.read(checksum_member).decode("utf-8-sig"))))
            expected = {row["filename"]: row["sha256"] for row in checksums}
            if (len(members) != expected_count or len(expected) != len(checksums)
                    or {Path(name).name for name in members} != set(expected)):
                raise ValueError(f"Unexpected {device} image count or checksum manifest.")
            records[device] = []
            for index, member in enumerate(members):
                filename = Path(member).name
                parsed = re.fullmatch(r"(\d{8})_([URS])_500_(roll|slap)_(\d{2})\.png", filename)
                if parsed is None or parsed[2] != device or parsed[3] != ("roll" if device == "U" else "slap"):
                    raise ValueError(f"Invalid single-finger PNG filename: {member}")
                subject, finger = parsed[1], int(parsed[4])
                if not 1 <= finger <= 10:
                    raise ValueError(f"Invalid single-finger position: {member}")
                payload = archive.read(member)
                digest = hashlib.sha256(payload).hexdigest()
                if digest != expected[filename]:
                    raise ValueError(f"Official image checksum mismatch: {member}")
                with Image.open(io.BytesIO(payload)) as image:
                    image.load()
                    if image.format != "PNG" or image.mode != "L" or min(image.size) < 16:
                        raise ValueError(f"Invalid grayscale PNG geometry: {member}")
                    if "dpi" in image.info and any(abs(value - 500) > 1 for value in image.info["dpi"]):
                        raise ValueError(f"PNG resolution disagrees with its 500ppi path: {member}")
                path = destination / "images" / device / filename
                publish(path, payload)
                records[device].append({
                    "record": Path(filename).stem, "subject": subject, "device": device,
                    "source_finger": finger, "finger": finger, "correction": "",
                    "member": member, "image_sha256": digest,
                    "path": str(path.resolve()), "plain_path": str(path.resolve()) if device != "U" else "",
                })
                if (index + 1) % 100 == 0:
                    replace_json(work / "status.json", {"phase": "preparing", "device": device,
                                                       "images": index + 1, "total": expected_count})
                    print(f"SD302b PREPARE {device}: {index + 1}/{expected_count}", flush=True)
    queries = records["R"] + records["S"]
    probes, galleries, exclusions = build_cohort(records["U"], queries)
    if len(probes) != 1996 or len(exclusions) != 4:
        raise ValueError("SD302b cohort differs from the approved errata policy.")
    write_csv(destination / "all_probes.csv", FIELDS, queries)
    write_csv(destination / "probes.csv", FIELDS, probes)
    write_csv(destination / "gallery.csv", FIELDS, galleries)
    write_csv(destination / "exclusions.csv", ["record", "reason"], exclusions)
    write_json(destination / "cohort.json", {
        "queries_before_errata": len(queries), "probes": len(probes), "galleries": len(galleries),
        "subjects": len({row["subject"] for row in probes}),
        "genuine_pairs": len(probes), "impostor_pairs": len(probes) * (len(galleries) - 1),
        "confirmed_R_corrections": sum(bool(row["correction"]) for row in probes),
        "unconfirmed_S_quarantined": len(exclusions), "source_ppi": 500,
        "query_devices": {device: sum(row["device"] == device for row in probes) for device in ("R", "S")},
    })
    receipt(work, destination / "completion.json", [
        path for path in destination.rglob("*") if path.is_file() and path.name != "completion.json"
    ])
    return probes, galleries

def benchmark(work: Path, probes: list[dict], galleries: list[dict], nbis: NBIS, workers: int) -> None:
    output = work / "benchmark"
    if (output / "completion.json").exists():
        verify_receipt(output / "completion.json")
        return
    selected: list[dict] = []
    for device in ("R", "S"):
        selected.extend([row for row in probes if row["device"] == device][:10])
    gallery_dir = work / "templates/gallery"
    gc = {row["record"]: int(row["minutiae"]) for row in read_manifest(gallery_dir / "counts.csv")}
    timings = []
    for method in METHODS:
        replace_json(work / "status.json", {"phase": "benchmark", "method": method})
        probe_dir = work / "templates/plain" / method
        pc = {row["record"]: int(row["minutiae"]) for row in read_manifest(probe_dir / "counts.csv")}
        started = time.monotonic()
        def chunk(start: int) -> int:
            pairs = [(probe_dir / f"{probe['record']}.xyt", gallery_dir / f"{gallery['record']}.xyt")
                     for probe in selected[start:start + 4] for gallery in galleries
                     if pc[probe["record"]] >= 10 and gc[gallery["record"]] >= 10]
            directory = output / method / str(start)
            values = nbis.score(pairs, directory)
            directory.mkdir(parents=True, exist_ok=True)
            np.save(directory / "scores.npy", np.array(values, dtype=np.int32), allow_pickle=False)
            return len(pairs)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            valid_pairs = sum(executor.map(chunk, range(0, len(selected), 4)))
        seconds = time.monotonic() - started
        timings.append({"method": method, "seconds": seconds, "valid_pairs": valid_pairs,
                        "attempted_pairs": len(selected) * len(galleries),
                        "estimated_full_matching_seconds": seconds * len(probes) / len(selected)})
        print(f"SD302b BENCHMARK {method}: {seconds:.1f}s, {valid_pairs} valid pairs", flush=True)
    write_json(output / "timings.json", {
        "probe_records": [row["record"] for row in selected], "workers": workers, "methods": timings,
        "estimated_total_matching_seconds": sum(row["estimated_full_matching_seconds"] for row in timings),
        "scope": "matching only; fixed 10 R and 10 S probes; no score-based setting selection",
    })
    receipt(work, output / "completion.json", [
        path for path in output.rglob("*") if path.is_file() and path.name != "completion.json"
    ])

def analyze_endpoints(work: Path, probes: list[dict], galleries: list[dict]) -> None:
    output = work / "analysis"
    if (output / "completion.json").exists():
        verify_receipt(output / "completion.json")
        return
    rows, contrasts, completions = [], [], []
    for target in TARGET_FARS:
        directory = output / f"far_{target:g}"
        analyze(work, probes, galleries, TRACKS, target, directory)
        completions.append(directory / "completion.json")
        for row in read_manifest(directory / "recognition.csv"):
            for source, dest in (("frr_percent", "tar_percent"),
                                 ("ci95_high_percent", "tar_ci95_low_percent"),
                                 ("ci95_low_percent", "tar_ci95_high_percent")):
                row[dest] = 100 - float(row[source]) if row[source] else ""
            rows.append(row)
        for row in read_manifest(directory / "paired_contrasts.csv"):
            contrasts.append({**row, "far": target})
    write_csv(output / "recognition.csv", list(rows[0]), rows)
    write_csv(output / "paired_contrasts.csv", list(contrasts[0]), contrasts)
    write_json(output / "specification.json", {
        "target_fars": TARGET_FARS, "main_far": 0.0001, "bootstrap_draws": 2000, "seed": 481,
        "shared_participant_draws": True, "gallery_fixed": True,
        "interpretation": "common NBIS restoration comparison; not full FLARE reproduction",
    })
    subjects = sorted({row["subject"] for row in probes})
    clusters = np.array([subjects.index(row["subject"]) for row in probes])
    gallery_keys = [(row["subject"], int(row["finger"])) for row in galleries]
    genuine = np.array([gallery_keys.index((row["subject"], int(row["finger"]))) for row in probes])
    multiplicities = np.random.default_rng(481).multinomial(
        len(subjects), np.full(len(subjects), 1 / len(subjects)), size=2000,
    )
    counts = {row["record"]: int(row["minutiae"])
              for row in read_manifest(work / "templates/gallery/counts.csv")}
    gc = np.array([counts[row["record"]] for row in galleries])
    subgroups = []
    for method in METHODS:
        scores = np.load(work / "evaluation/plain" / method / "scores.npy", allow_pickle=False)
        counts = {row["record"]: int(row["minutiae"])
                  for row in read_manifest(work / "templates/plain" / method / "counts.csv")}
        pc = np.array([counts[row["record"]] for row in probes])
        for device in ("R", "S"):
            selected = np.array([row["device"] == device for row in probes])
            if not selected.any():
                continue
            for target in TARGET_FARS:
                result = histogram_metrics(scores[selected], pc[selected], gc, genuine[selected],
                                           clusters[selected], multiplicities, target)
                frr = result["frr"]
                valid = np.isfinite(frr[1:])
                interval = np.percentile(100 * frr[1:][valid], [2.5, 97.5]) if valid.any() else (None, None)
                subgroups.append({
                    "device": device, "method": method, "far": target, "probes": int(selected.sum()),
                    "tar_percent": 100 * (1 - frr[0]) if np.isfinite(frr[0]) else "",
                    "frr_percent": 100 * frr[0] if np.isfinite(frr[0]) else "",
                    "frr_ci95_low_percent": interval[0], "frr_ci95_high_percent": interval[1],
                    "rank_1_percent": 100 * result["rank"]["rank_1"][0],
                    "invalid_bootstrap_draws": int((~valid).sum()),
                    "probe_failure_rate": result["probe_failure_rate"],
                })
    write_csv(output / "acquisition_subgroups.csv", list(subgroups[0]), subgroups)
    receipt(work, output / "completion.json", [
        output / "recognition.csv", output / "paired_contrasts.csv", output / "specification.json",
        output / "acquisition_subgroups.csv", *completions,
    ])
