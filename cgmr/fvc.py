import json
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from replication.data import (
    DPI, MANIFEST_FIELDS, assign_splits, audit, prepare, read_manifest, verify_splits,
)
from replication.evaluation import SCORE_FIELDS, arrays_by_db
from replication.integrity import file_hash, write_csv, write_json
from replication.minutiae_experiment import (
    bootstrap_cap, calibrate_matching_prediction, checked_image, load_labels,
    prepare_labels, receipt, score_templates, train, training_cases, verify_receipt,
)
from replication.minutiae_restoration import MinutiaeUNet
from replication.minutiae_scaling import summarize_conditions
from replication.pairs import freeze_pairs
from replication.runtime import configure
from replication.statistics import FAR_TARGETS, macro_det

from .common import (
    FVC_SHA256, REPO, WIDTHS, Processor, nbis_at, output_root, protocol, simulation_at, verify_models,
)


def verify_prepared(prepared: Path) -> None:
    expected = json.loads((REPO / "protocol/fvc-manifest.json").read_text())
    if file_hash(prepared / "preparation/manifest.csv") != expected["manifest_sha256"]:
        raise ValueError("Prepared FVC manifest differs from the paper corpus.")
    for split, sha256 in expected["pairs_sha256"].items():
        if file_hash(prepared / "pairs" / f"{split}.csv") != sha256:
            raise ValueError(f"Prepared FVC pair list differs: {split}")


def prepare_fvc(args) -> None:
    inputs = [args.archive] if args.archive else [args.fvc_root]
    work = output_root(args.out, inputs)
    if args.archive:
        if file_hash(args.archive) != FVC_SHA256:
            raise ValueError("FVC archive SHA-256 differs from the experiment release.")
        audit(args.archive, work / "data", work / "preparation", REPO / "README.md")
    else:
        rows = []
        for (year, db), dpi in DPI.items():
            for finger in range(1, 111):
                group = "A" if finger <= 100 else "B"
                for impression in range(1, 9):
                    relative = f"{year}/{db}_{group}/{finger}_{impression}.tif"
                    path = args.fvc_root / relative
                    with Image.open(path) as image:
                        image.load()
                        width, height = image.size
                    rows.append({
                        "relative_path": relative, "dataset": year, "db": db, "set": group,
                        "finger_id": str(finger), "impression_id": str(impression),
                        "identity": f"{year}_{db}_{finger:03d}", "sha256": file_hash(path),
                        "width": str(width), "height": str(height), "source_dpi": str(dpi),
                        "condition": "unknown", "leakage_group": "", "split": "",
                    })
        rows.sort(key=lambda r: (r["dataset"], r["db"], int(r["finger_id"]), int(r["impression_id"])))
        assign_splits(rows)
        verify_splits(rows)
        write_csv(work / "preparation/manifest.csv", MANIFEST_FIELDS, rows)
        target = work / "data"
        if target.is_symlink():
            if target.resolve() != args.fvc_root.resolve():
                raise ValueError("Prepared FVC data link changed.")
        elif target.exists():
            raise ValueError("Prepared data must be a link to --fvc-root.")
        else:
            target.symlink_to(args.fvc_root.resolve(), target_is_directory=True)
    expected = json.loads((REPO / "protocol/fvc-manifest.json").read_text())
    if file_hash(work / "preparation/manifest.csv") != expected["manifest_sha256"]:
        raise ValueError("FVC image bytes differ from the paper corpus; verify Set A+B and the release.")
    prepare(work / "data", work / "preparation")
    freeze_pairs(work / "preparation", work / "pairs")
    print(f"FVC prepared: 7,920 images. Output: {work}", flush=True)


def compare_fvc(work: Path, split: str, condition: str, sources: dict[str, Path]) -> None:
    output = work / "analysis" / split / condition
    if (output / "completion.json").exists():
        verify_receipt(output / "completion.json")
        return
    methods, populations, keys = {}, None, None
    for method, source in sources.items():
        verify_receipt(source.parent / "completion.json")
        rows = read_manifest(source)
        current = [(r["pair_id"], r["label"], r["probe_path"], r["gallery_path"]) for r in rows]
        arrays, fingers = arrays_by_db(source)
        if keys is not None and (current != keys or fingers != populations):
            raise ValueError("Methods must share the same ordered FVC pairs and finger populations.")
        methods[method], populations, keys = arrays, fingers, current
        far, frr, thresholds = macro_det(arrays)
        write_csv(output / f"{method}_det.csv", ["threshold", "far", "frr"], (
            {"threshold": int(t), "far": float(a), "frr": float(b)}
            for t, a, b in zip(thresholds, far, frr)
        ))
    points, draws, maxima = bootstrap_cap(methods, populations)
    metrics = [{"method": name, "far_target": float(target), "macro_frr": float(value),
                "target_attainable": bool(maxima[name] >= target)}
               for name, values in points.items() for target, value in zip(FAR_TARGETS, values)]
    contrasts = []
    for a, b in combinations(methods, 2):
        low, high = np.percentile(100 * (draws[a] - draws[b]), [2.5, 97.5])
        contrasts.append({
            "a": a, "b": b, "far": 0.001,
            "delta_frr_pp": float(100 * (points[a][0] - points[b][0])),
            "ci95_low_pp": float(low), "ci95_high_pp": float(high),
            "draws": 2000, "seed": 481, "multiple_testing_control": False,
        })
    write_csv(output / "common_far.csv", list(metrics[0]), metrics)
    write_csv(output / "paired_contrasts.csv", list(contrasts[0]), contrasts)
    write_csv(output / "paired_draws.csv", list(draws), (
        {method: float(values[i]) for method, values in draws.items()} for i in range(2000)
    ))
    write_json(output / "bootstrap_design.json", {
        "draws": 2000, "seed": 481, "populations": populations,
        "databases": [[db["dataset"], db["db"]] for db in next(iter(methods.values()))],
        "resampling": "same ordered DB-stratified finger multiplicities across methods and conditions",
    })
    receipt(work, output / "completion.json", [path for path in output.iterdir() if path.is_file()])


def evaluate_fvc(args) -> None:
    configure()
    verify_prepared(args.prepared)
    work = output_root(args.out, [args.prepared, args.models, args.nbis, args.bid, args.mnist])
    verify_models(args.models)
    nbis = nbis_at(args.nbis)
    simulation = simulation_at(args.bid, args.mnist)
    methods = ("raw", "flare_unetenh", "flare_priorenh", "CGMR_C")
    if args.include_reference:
        methods += ("CGMR_D",)
    trained_method = None
    if args.trained_cgmr_root:
        completion = json.loads((args.trained_cgmr_root / "training_completion.json").read_text())
        trained_method = "CGMR_C" if completion["supervision_variant"] == "consensus_full" else "CGMR_D"
        if trained_method not in methods:
            raise ValueError("Use --include-reference to evaluate a retrained reference arm.")
    protocol(work, {
        "experiment": "FVC", "methods": methods, "nbis": nbis.hashes, "device": args.device,
        "simulation": simulation.configuration, "model_manifest": verify_models(args.models),
        "prepared_manifest_sha256": file_hash(args.prepared / "preparation/manifest.csv"),
        "retrained_checkpoint_sha256": file_hash(args.trained_cgmr_root / "selected.pt")
        if args.trained_cgmr_root else None,
    })
    manifest = {r["relative_path"]: r for r in read_manifest(args.prepared / "preparation/manifest.csv")}
    for split in ("test_synthetic", "test_external"):
        pairs = read_manifest(args.prepared / "pairs" / f"{split}.csv")
        templates, counts = {}, {}
        galleries = sorted({r["gallery_path"] for r in pairs})

        def gallery(relative):
            path = work / "templates" / split / "gallery" / Path(relative).with_suffix(".xyt")
            count = Processor("raw", args.models, args.flare_source, args.device).extract(
                checked_image(manifest[relative], args.prepared / "data"), path, nbis)
            return relative, path, count

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for relative, path, count in executor.map(gallery, galleries):
                templates[("gallery", relative)], counts[("gallery", relative)] = path, count
        probes = sorted({r["probe_path"] for r in pairs})
        for family, severity in simulation.conditions:
            condition = f"{family}_{severity}"
            for method in methods:
                unit = work / "evaluation" / split / method / condition
                if (unit / "completion.json").exists():
                    verify_receipt(unit / "completion.json")
                    continue
                processor = Processor(
                    method, args.models, args.flare_source, args.device,
                    args.trained_cgmr_root if method == trained_method else None,
                )
                extraction = []
                for index, relative in enumerate(probes):
                    image = checked_image(manifest[relative], args.prepared / "data")
                    image, _ = simulation.degrade(image, relative, family, severity, 20261110)
                    path = work / "templates" / split / method / condition / Path(relative).with_suffix(".xyt")
                    count = processor.extract(image, path, nbis)
                    templates[(method, relative)], counts[(method, relative)] = path, count
                    extraction.append({"relative_path": relative, "minutiae": count})
                    if (index + 1) % 100 == 0:
                        print(f"{split}/{condition}/{method}: {index+1}/{len(probes)}", flush=True)
                processor.verify()
                del processor
                torch.cuda.empty_cache()
                scores = score_templates(pairs, templates, counts, method, nbis, work / "matching", args.workers)
                write_csv(unit / "scores.csv", SCORE_FIELDS, scores)
                write_csv(unit / "extraction.csv", list(extraction[0]), extraction)
                write_json(unit / "configuration.json", {
                    "method": method, "condition": condition, "gallery": "unmodified_MINDTCT",
                    "pairs_sha256": file_hash(args.prepared / "pairs" / f"{split}.csv"),
                    "protocol_sha256": file_hash(work / "protocol.json"),
                })
                receipt(work, unit / "completion.json",
                        [unit / name for name in ("scores.csv", "extraction.csv", "configuration.json")])
            compare_fvc(work, split, condition, {
                method: work / "evaluation" / split / method / condition / "scores.csv" for method in methods
            })
        summarize_conditions(work, split, [f"{a}_{b}" for a, b in simulation.conditions])
    verify_models(args.models)
    print(f"FVC complete: {work / 'analysis'}", flush=True)


def train_fvc(args) -> None:
    configure()
    verify_prepared(args.prepared)
    if not torch.cuda.is_available():
        raise RuntimeError("The paper training protocol requires a CUDA GPU.")
    work = output_root(args.out, [args.prepared, args.nbis, args.bid, args.mnist])
    nbis = nbis_at(args.nbis)
    simulation = simulation_at(args.bid, args.mnist)
    variant = "consensus_full" if args.arm == "consensus" else "reference_full"
    protocol(work, {
        "experiment": "FVC_training", "arm": variant, "nbis": nbis.hashes,
        "simulation": simulation.configuration, "epochs": 50, "batch": 8, "widths": WIDTHS,
        "prepared_manifest_sha256": file_hash(args.prepared / "preparation/manifest.csv"),
    })
    (work / "temporary").mkdir(exist_ok=True)
    prepare_labels(work, args.prepared, nbis, args.workers)
    rows = [row for row in training_cases(args.prepared, simulation)
            if len(load_labels(work, row["relative_path"])[0]) > 0]
    if len(rows) != 2671:
        raise ValueError(f"Training consensus-source population differs: {len(rows)} != 2671.")
    write_csv(work / "training_cases.csv", list(rows[0]), rows)
    validation = read_manifest(args.prepared / "preparation/validation_sources.csv")
    raw = Processor("raw", REPO / "models", REPO / "third_party/flare", "cuda")
    for row in validation:
        image = checked_image(row, args.prepared / "data")
        for family, severity in simulation.conditions[1:]:
            degraded, _ = simulation.degrade(image, row["relative_path"], family, severity, 20261110)
            path = work / "validation_templates" / f"{family}_{severity}" / Path(
                row["relative_path"]).with_suffix(".xyt")
            raw.extract(degraded, path, nbis)
    model = train(work, args.prepared, 0, 50, args.workers, True, simulation, WIDTHS, "image_only", variant)
    completion = json.loads((work / "training_completion.json").read_text())
    support = json.loads((work / "restoration_validation_support.json").read_text())
    if completion["updates"] != 16700 or support["supervised_cases"] != 413:
        raise ValueError("Training budget or supported checkpoint-validation population differs from the paper.")
    confidence = calibrate_matching_prediction(
        work, args.prepared, nbis, model, 0, args.workers, simulation, "image_only")
    print(f"Training completed. Selected checkpoint: {work / 'selected.pt'}, confidence: {confidence}", flush=True)
