"""Paper numerical core, extracted without changing the retained definitions."""

import json

import math

import os

import tempfile

from collections import defaultdict

from concurrent.futures import ThreadPoolExecutor

from pathlib import Path

import numpy as np

import torch

from torch.utils.data import DataLoader, Dataset

from .checkpoint import replace_json

from .data import normalize, read_manifest

from .evaluation import SCORE_FIELDS, arrays_by_db

from .fingerprint_degradation import crop_pair, degrade

from .integrity import SEED, file_hash, publish, stable_seed, write_csv, write_json

from .minutiae_restoration import Conditioning, MinutiaeUNet, Points, decode, image_points, conditioning_input, trusted_points, missing_points, nist_points, prediction_loss, register_minutiae, restoration_supervision, supervision, SupervisionVariant, ablation_supervision

from .nbis import NBIS, parse_xyt

from .runtime import restore_rng, rng_state

from .simulation import Simulation

from .statistics import FAR_TARGETS, macro_det, pair_weights

CONDITIONS = [("identity", "none")] + [
    (family, severity) for family in ("dry_like", "wet_like")
    for severity in ("mild", "moderate", "severe")
]

CONFIDENCES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

def simulation_conditions(simulation: Simulation | None) -> list[tuple[str, str]]:
    return list(simulation.conditions) if simulation is not None else CONDITIONS

def label_path(work: Path, relative: str) -> Path:
    return work / "labels" / Path(relative).with_suffix(".npz")

def clean_path(work: Path, relative: str) -> Path:
    return work / "clean_templates" / Path(relative).with_suffix(".xyt")

def case_path(work: Path, relative: str, family: str, severity: str) -> Path:
    return work / "training_templates" / f"{family}_{severity}" / Path(relative).with_suffix(".xyt")

def load_labels(work: Path, relative: str) -> tuple[Points, Points]:
    with np.load(label_path(work, relative), allow_pickle=False) as saved:
        return saved["confirmed"], saved["all_reference"]

def save_points(path: Path, points: np.ndarray) -> None:
    text = "".join(" ".join(map(str, row)) + "\n" for row in points.tolist())
    publish(path, text.encode())

def extract_points(image: np.ndarray, nbis: NBIS, scratch: Path) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="extract-", dir=scratch) as temporary:
        nbis.extract(image, Path(temporary))
        return parse_xyt(Path(temporary) / "template.xyt")

def checked_image(row: dict, data: Path) -> np.ndarray:
    path = data / row["relative_path"]
    if file_hash(path) != row["sha256"]:
        raise ValueError(f"Input image changed: {path}")
    return normalize(path, int(row["source_dpi"]))

def prepare_labels(work: Path, parent: Path, nbis: NBIS, workers: int) -> None:
    done = work / "labels_completion.json"
    if done.exists():
        verify_receipt(done)
        return
    rows = read_manifest(parent / "preparation/manifest.csv")
    selected = [r for r in rows if r["split"] in ("train", "validation")]
    scratch = work / "temporary"
    data = parent / "data"

    def extract(row: dict) -> None:
        path = clean_path(work, row["relative_path"])
        if not path.exists():
            save_points(path, extract_points(checked_image(row, data), nbis, scratch))

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index, _ in enumerate(executor.map(extract, selected), 1):
            if index % 100 == 0:
                print(f"Clean extraction: {index}/{len(selected)}", flush=True)
    identities: dict[str, list[dict]] = defaultdict(list)
    for row in selected:
        identities[row["identity"]].append(row)
    summary = []
    for index, row in enumerate(selected, 1):
        path = label_path(work, row["relative_path"])
        if path.exists():
            continue
        image = checked_image(row, data)
        source = image_points(parse_xyt(clean_path(work, row["relative_path"])), image.shape)
        supports = np.zeros(len(source), dtype=np.int16)
        others = sorted(
            (r for r in identities[row["identity"]] if r["sha256"] != row["sha256"]),
            key=lambda r: (-len(parse_xyt(clean_path(work, r["relative_path"]))),
                           r["relative_path"]),
        )[:3]
        registrations = 0
        for other in others:
            other_image = checked_image(other, data)
            target = image_points(parse_xyt(clean_path(work, other["relative_path"])), other_image.shape)
            matches = register_minutiae(source, target)
            if len(matches):
                registrations += 1
                supports[matches[:, 0]] += 1
        confirmed = source[supports >= 2]
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, confirmed=confirmed, all_reference=source, supports=supports)
        summary.append({
            "image": row["relative_path"], "split": row["split"],
            "raw_points": len(source), "confirmed_points": len(confirmed),
            "registered_impressions": registrations,
        })
        if index % 100 == 0:
            replace_json(work / "status.json", {
                "phase": "consensus_labels", "images_done": index, "images_total": len(selected),
            })
            print(f"Consensus labels: {index}/{len(selected)}", flush=True)
    # Reconstruct the summary on resume as well.
    summary = []
    for row in selected:
        with np.load(label_path(work, row["relative_path"]), allow_pickle=False) as saved:
            summary.append({
                "image": row["relative_path"], "split": row["split"],
                "raw_points": len(saved["all_reference"]),
                "confirmed_points": len(saved["confirmed"]),
                "maximum_support": int(saved["supports"].max()) if len(saved["supports"]) else 0,
            })
    write_csv(work / "labels_summary.csv", list(summary[0]), summary)
    paths = [clean_path(work, r["relative_path"]) for r in selected]
    paths += [label_path(work, r["relative_path"]) for r in selected]
    receipt(work, done, paths + [work / "labels_summary.csv"])

def training_cases(parent: Path, simulation: Simulation | None = None) -> list[dict]:
    rows = read_manifest(parent / "preparation/train_sources.csv")
    conditions = simulation_conditions(simulation)[1:]
    return [{
        **row, "family": conditions[stable_seed(row["relative_path"]) % len(conditions)][0],
        "severity": conditions[stable_seed(row["relative_path"]) % len(conditions)][1],
    } for row in rows]

class TrainingSet(Dataset):
    def __init__(
        self, work: Path, parent: Path, rows: list[dict], threshold: int, epoch: int,
        restore_missing: bool = False,
        simulation: Simulation | None = None,
        conditioning: Conditioning = "hard",
        supervision_variant: SupervisionVariant | None = None,
    ):
        if supervision_variant is not None and (not restore_missing or conditioning != "image_only"):
            raise ValueError("Supervision ablations require image-only restoration training.")
        self.work, self.parent, self.rows = work, parent, rows
        self.threshold, self.epoch = threshold, epoch
        self.restore_missing = restore_missing
        self.simulation = simulation
        self.conditioning = conditioning
        self.supervision_variant = supervision_variant

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        row = self.rows[index]
        image = normalize(self.parent / "data" / row["relative_path"], int(row["source_dpi"]))
        corrupt = self.simulation.degrade if self.simulation is not None else degrade
        degraded, _ = corrupt(image, row["relative_path"], row["family"], row["severity"], SEED)
        points = (np.empty((0, 4), dtype=np.float32) if self.conditioning == "image_only"
                  else image_points(parse_xyt(case_path(
            self.work, row["relative_path"], row["family"], row["severity"],
        )), image.shape))
        confirmed, reference = load_labels(self.work, row["relative_path"])
        _, cropped, (top, left) = crop_pair(image, degraded, row["relative_path"], self.epoch)
        if self.restore_missing:
            trusted = trusted_points(points, self.threshold, self.conditioning)
            missing = missing_points(confirmed, trusted)
            if len(missing) == 0:
                raise ValueError(f"Training source has no supervised missing points: {row['relative_path']}")
            inside = ((missing[:, 0] >= left) & (missing[:, 0] < left + 192)
                      & (missing[:, 1] >= top) & (missing[:, 1] < top + 192))
            if not inside.any():
                rng = np.random.default_rng(stable_seed(
                    f"{SEED}|missing_crop|{self.epoch}|{row['relative_path']}",
                ))
                point = missing[int(rng.integers(len(missing)))]
                top = int(np.clip(point[1] - 96, 0, max(0, image.shape[0] - 192)))
                left = int(np.clip(point[0] - 96, 0, max(0, image.shape[1] - 192)))
                padded = np.pad(degraded, (
                    (0, max(0, 192 - image.shape[0])), (0, max(0, 192 - image.shape[1])),
                ), mode="reflect")
                cropped = padded[top:top + 192, left:left + 192].copy()
        def crop(points: Points) -> Points:
            moved = points.copy()
            moved[:, :2] -= (left, top)
            return moved[(moved[:, 0] >= 0) & (moved[:, 0] < 192)
                         & (moved[:, 1] >= 0) & (moved[:, 1] < 192)]
        valid_shape = (min(192, image.shape[0] - top), min(192, image.shape[1] - left))
        if self.restore_missing:
            # Determine missing targets before cropping; an outside anchor still
            # suppresses an inside prediction in the deployed full-image decoder.
            target = restoration_supervision(
                crop(missing), crop(reference), points[:0], cropped.shape, valid_shape,
            )
            if target["positive"].sum() == 0:
                raise ValueError(f"Missing-point crop has no positive: {row['relative_path']}")
        else:
            target = supervision(crop(confirmed), crop(reference), cropped.shape, valid_shape)
        if self.supervision_variant is not None:
            target = ablation_supervision(
                crop(confirmed), crop(reference), cropped.shape, self.supervision_variant, valid_shape,
            )
        return conditioning_input(cropped, crop(points), self.threshold, self.conditioning), target

def validation_samples(
    work: Path, parent: Path, threshold: int, restore_missing: bool = False,
    simulation: Simulation | None = None,
    conditioning: Conditioning = "hard",
    supervision_variant: SupervisionVariant | None = None,
) -> list[tuple]:
    if supervision_variant is not None and (not restore_missing or conditioning != "image_only"):
        raise ValueError("Supervision ablations require image-only restoration validation.")
    samples = []
    corrupt = simulation.degrade if simulation is not None else degrade
    for row in read_manifest(parent / "preparation/validation_sources.csv"):
        image = checked_image(row, parent / "data")
        confirmed, reference = load_labels(work, row["relative_path"])
        for family, severity in simulation_conditions(simulation)[1:]:
            degraded, _ = corrupt(image, row["relative_path"], family, severity, SEED)
            raw = image_points(parse_xyt(
                work / "validation_templates" / f"{family}_{severity}"
                / Path(row["relative_path"]).with_suffix(".xyt"),
            ), image.shape)
            target = (restoration_supervision(
                confirmed, reference, trusted_points(raw, threshold, conditioning), image.shape,
            ) if restore_missing else supervision(confirmed, reference, image.shape))
            # Keep the original consensus-supported validation population in every arm.
            if supervision_variant is not None and target["positive"].sum() > 0:
                target = ablation_supervision(confirmed, reference, image.shape, supervision_variant)
            samples.append((conditioning_input(degraded, raw, threshold, conditioning), target,
                            image.shape, raw, confirmed, reference, row["relative_path"]))
    return samples

def validation_loss(model: MinutiaeUNet, samples: list[tuple], device: str) -> float:
    values = []
    model.eval()
    with torch.no_grad():
        for image, target, *_ in samples:
            loss = prediction_loss(model(image[None].to(device)), {
                key: value[None].to(device) for key, value in target.items()
            })
            values.append(float(loss))
    value = float(np.mean(values))
    if not math.isfinite(value):
        raise ValueError("Nonfinite validation loss.")
    return value

def train(
    work: Path, parent: Path, threshold: int, epochs: int, workers: int,
    restore_missing: bool = False,
    simulation: Simulation | None = None,
    widths: tuple[int, int, int, int] = (16, 32, 64, 128),
    conditioning: Conditioning = "hard",
    supervision_variant: SupervisionVariant | None = None,
) -> MinutiaeUNet:
    device = "cuda"
    torch.manual_seed(SEED)
    model = MinutiaeUNet(widths).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    rows = read_manifest(work / "training_cases.csv")
    if restore_missing:
        selection = []
        eligible = []
        for row in rows:
            confirmed, _ = load_labels(work, row["relative_path"])
            raw = (np.empty((0, 4), dtype=np.int64) if conditioning == "image_only" else
                   parse_xyt(case_path(work, row["relative_path"], row["family"], row["severity"])))
            # Only distances enter the eligibility rule; normalized image height
            # is needed to put raw and reference coordinates in the same frame.
            image = checked_image(row, parent / "data")
            points = image_points(raw, image.shape)
            missing = missing_points(confirmed, trusted_points(points, threshold, conditioning))
            reason = ("unsupported_consensus" if len(confirmed) == 0 else
                      "no_restorable_missing_points" if len(missing) == 0 else "selected")
            selection.append({"relative_path": row["relative_path"], "status": reason,
                              "confirmed": len(confirmed), "missing": len(missing)})
            if reason == "selected":
                eligible.append(row)
        write_csv(work / "restoration_training_selection.csv", list(selection[0]), selection)
        if not eligible:
            raise ValueError("No training source has supervised restorable missing points.")
        write_csv(work / "restoration_train_sources.csv", list(eligible[0]), eligible)
        print(f"RESTORATION TRAINING SOURCES: {len(eligible)}/{len(rows)}; "
              "unsupported or anchor-covered sources are explicitly excluded.", flush=True)
        rows = eligible
    samples = validation_samples(
        work, parent, threshold, restore_missing, simulation, conditioning, supervision_variant,
    )
    if restore_missing:
        supported = [sample for sample in samples if sample[1]["positive"].sum() > 0]
        write_json(work / "restoration_validation_support.json", {
            "total_cases": len(samples), "supervised_cases": len(supported),
            "unsupported_or_anchor_covered_cases": len(samples) - len(supported),
            "matching_validation_excludes_no_attempts": True,
        })
        if not supported:
            raise ValueError("No validation case has supervised missing points for checkpoint selection.")
        samples = supported
    last, selected = work / "last.pt", work / "selected.pt"
    start, best, updates = 0, math.inf, 0
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=False)
        if saved["protocol_sha256"] != file_hash(work / "protocol.json"):
            raise ValueError("Checkpoint protocol mismatch.")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng"])
        start, best, updates = saved["epoch"], saved["best"], saved["updates"]
    for epoch in range(start + 1, epochs + 1):
        replace_json(work / "status.json", {"phase": "training", "epoch": epoch, "epochs": epochs})
        generator = torch.Generator().manual_seed(SEED + epoch)
        loader = DataLoader(TrainingSet(
            work, parent, rows, threshold, epoch, restore_missing, simulation, conditioning,
            supervision_variant,
        ),
                            batch_size=8, shuffle=True, generator=generator,
                            num_workers=workers, pin_memory=True)
        model.train()
        losses = []
        for index, (image, target) in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = prediction_loss(model(image.to(device)), {
                key: value.to(device) for key, value in target.items()
            })
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            losses.append(float(loss.detach()))
            if index % 50 == 0:
                print(f"Train epoch {epoch}: {index}/{len(loader)}, loss={np.mean(losses):.6f}", flush=True)
        value = validation_loss(model, samples, device)
        improved = value < best
        if improved:
            best = value
            torch.save({key: tensor.detach().cpu() for key, tensor in model.state_dict().items()}, selected)
        write_json(work / f"epoch_{epoch:02d}.json", {
            "epoch": epoch, "updates": updates, "training_loss": float(np.mean(losses)),
            "validation_loss": value, "selected": improved,
        })
        temporary = last.with_suffix(".part")
        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "epoch": epoch, "updates": updates, "best": best, "rng": rng_state(),
            "protocol_sha256": file_hash(work / "protocol.json"),
        }, temporary)
        os.replace(temporary, last)
        print(f"EPOCH {epoch} COMPLETE: validation={value:.6f}, best={best:.6f}", flush=True)
    model.load_state_dict(torch.load(selected, map_location=device, weights_only=True))
    model.eval()
    write_json(work / "training_completion.json", {
        "epochs": epochs, "updates": updates, "selected_validation_loss": best,
        "selected_sha256": file_hash(selected),
        "training_sources": len(rows), "restore_missing": restore_missing,
        "widths": widths, "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "conditioning": conditioning,
        **({"supervision_variant": supervision_variant} if supervision_variant is not None else {}),
    })
    return model

def score_templates(
    pairs: list[dict], templates: dict[tuple[str, str], Path], counts: dict[tuple[str, str], int],
    method: str, nbis: NBIS, scratch: Path, workers: int,
) -> list[dict]:
    def match(start: int) -> list[dict]:
        chunk = pairs[start:start + 1024]
        valid = [counts[(method, row["probe_path"])] >= 10
                 and counts[("gallery", row["gallery_path"])] >= 10 for row in chunk]
        mates = [(templates[(method, row["probe_path"])], templates[("gallery", row["gallery_path"])])
                 for row, ok in zip(chunk, valid) if ok]
        scores = iter(nbis.score(mates, scratch / "matching" / method / str(start)))
        return [{**row, "matchable": ok, "score": next(scores) if ok else "",
                 "failure_reason": "" if ok else "minutiae_lt10_probe_or_gallery"}
                for row, ok in zip(chunk, valid)]
    results = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for batch in executor.map(match, range(0, len(pairs), 1024)):
            results.extend(batch)
    return results

def select_matching_confidence(table: list[dict]) -> float:
    eligible = [row for row in table if row["all_conditions_target_attainable"]
                and math.isfinite(row["mean_macro_frr"])]
    if not eligible:
        raise ValueError("No prediction confidence attains FAR0.1% in every validation condition.")
    return float(min(eligible, key=lambda row: (row["mean_macro_frr"], -row["threshold"]))["threshold"])

def matching_validation_condition(
    work: Path, parent: Path, nbis: NBIS, model: MinutiaeUNet,
    family: str, severity: str, anchor: int, workers: int,
    simulation: Simulation | None = None,
    conditioning: Conditioning = "hard",
) -> None:
    path = work / "matching_validation" / f"{family}_{severity}"
    if (path / "completion.json").exists():
        verify_receipt(path / "completion.json")
        return
    replace_json(work / "status.json", {
        "phase": "matching_validation", "condition": f"{family}_{severity}",
    })
    pairs_path = parent / "pairs/validation.csv"
    corrupt = simulation.degrade if simulation is not None else degrade
    pairs = read_manifest(pairs_path)
    manifest = {row["relative_path"]: row for row in read_manifest(parent / "preparation/manifest.csv")}
    if not pairs:
        raise ValueError("Validation matching pair list is empty.")
    for row in pairs:
        if any(manifest[row[key]]["split"] != "validation" for key in ("probe_path", "gallery_path")):
            raise ValueError("Non-validation identity in matching selector.")
    methods = ["raw", "quality_filtered", *[f"confidence_{value:.1f}" for value in CONFIDENCES]]
    confidences = (*CONFIDENCES, 1.0) if conditioning != "hard" else CONFIDENCES
    if conditioning != "hard":
        methods.append("confidence_1.0")
    with tempfile.TemporaryDirectory(prefix="matching-validation-", dir=work / "temporary") as temporary:
        scratch = Path(temporary)
        templates = {}
        counts = {}
        for relative in sorted({row["gallery_path"] for row in pairs}):
            image = checked_image(manifest[relative], parent / "data")
            points = parse_xyt(clean_path(work, relative))
            image_points(points, image.shape)
            templates[("gallery", relative)] = clean_path(work, relative)
            counts[("gallery", relative)] = len(points)
        probes = sorted({row["probe_path"] for row in pairs})
        def probe(relative: str) -> tuple[str, np.ndarray, np.ndarray]:
            image = checked_image(manifest[relative], parent / "data")
            degraded, _ = corrupt(image, relative, family, severity, SEED)
            prepared = work / "validation_templates" / f"{family}_{severity}" / Path(relative).with_suffix(".xyt")
            raw = (parse_xyt(clean_path(work, relative)) if family == "identity" else
                   parse_xyt(prepared) if prepared.exists() else extract_points(degraded, nbis, scratch))
            return relative, degraded, raw
        extraction = []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for start in range(0, len(probes), workers):
                for relative, image, raw in executor.map(probe, probes[start:start + workers]):
                    points = image_points(raw, image.shape)
                    trusted = trusted_points(raw, anchor, conditioning)
                    variants = {"raw": raw, "quality_filtered": raw[raw[:, 3] >= anchor]}
                    with torch.no_grad():
                        output = model(conditioning_input(image, points, anchor, conditioning)[None].cuda())[0]
                        for confidence in confidences:
                            retained = trusted_points(points, anchor, conditioning)
                            restored = nist_points(decode(output, image.shape, confidence, retained, 0),
                                                   image.shape)
                            if not np.array_equal(restored[:len(trusted)], trusted):
                                raise ValueError(f"Validation export did not preserve anchor: {relative}")
                            variants[f"confidence_{confidence:.1f}"] = restored
                    for method, template in variants.items():
                        destination = scratch / method / Path(relative).with_suffix(".xyt")
                        save_points(destination, template)
                        templates[(method, relative)] = destination
                        counts[(method, relative)] = len(template)
                        extraction.append({"relative_path": relative, "method": method,
                                           "minutiae": len(template), "anchors": len(trusted)})
                if start % 100 < workers:
                    print(f"Matching validation extract {family}/{severity}: "
                          f"{min(start + workers, len(probes))}/{len(probes)}", flush=True)
        metrics = []
        files = []
        for method in methods:
            scores = path / method / "scores.csv"
            write_csv(scores, SCORE_FIELDS, score_templates(
                pairs, templates, counts, method, nbis, scratch, workers,
            ))
            arrays, _ = arrays_by_db(scores)
            frr, maximum = frr_at_far_cap(arrays)
            metrics.append({"method": method, "macro_frr": float(frr[0]),
                            "target_attainable": bool(maximum >= 0.001),
                            "maximum_attainable_far": float(maximum)})
            files.append(scores)
        write_json(path / "metrics.json", metrics)
        write_csv(path / "extraction.csv", list(extraction[0]), extraction)
        write_json(path / "configuration.json", {
            "pairs_sha256": file_hash(pairs_path), "model_sha256": file_hash(work / "selected.pt"),
            "protocol_sha256": file_hash(work / "protocol.json"), "anchor_threshold": anchor,
            "condition": [family, severity], "split": "validation", "seed": SEED,
            "gallery": "unmodified_MINDTCT", "all_attempts": True,
            "confidence_candidates": [*CONFIDENCES, 1.0],
            "confidence_1": "anchors_only" if conditioning == "hard" else "zero_predictions",
            "conditioning": conditioning,
        })
        files.extend(path / name for name in ("metrics.json", "extraction.csv", "configuration.json"))
        receipt(work, path / "completion.json", files)
    print(f"MATCHING VALIDATION COMPLETE: {family}/{severity}", flush=True)

def calibrate_matching_prediction(
    work: Path, parent: Path, nbis: NBIS, model: MinutiaeUNet, anchor: int, workers: int,
    simulation: Simulation | None = None,
    conditioning: Conditioning = "hard",
) -> float:
    conditions = simulation_conditions(simulation)
    path = work / "prediction_calibration.json"
    if path.exists():
        saved = json.loads(path.read_text())
        if (saved["model_sha256"] != file_hash(work / "selected.pt")
                or saved["pairs_sha256"] != file_hash(parent / "pairs/validation.csv")
                or saved["selector"] != "merged_validation_macro_FRR_at_FAR0.001"
                or saved.get("conditioning", "hard") != conditioning
                or saved["test_data_used"]):
            raise ValueError("Matching prediction calibration provenance mismatch.")
        verify_receipt(work / "matching_validation/completion.json")
        for family, severity in conditions:
            verify_receipt(work / "matching_validation" / f"{family}_{severity}" / "completion.json")
        return float(saved["threshold"])
    for family, severity in conditions:
        matching_validation_condition(
            work, parent, nbis, model, family, severity, anchor, workers, simulation, conditioning,
        )
    metrics = [json.loads((work / "matching_validation" / f"{family}_{severity}" / "metrics.json").read_text())
               for family, severity in conditions]
    table = []
    for confidence in (*CONFIDENCES, 1.0):
        method = ("quality_filtered" if confidence == 1 and conditioning == "hard"
                  else f"confidence_{confidence:.1f}")
        rows = [next(row for row in condition if row["method"] == method) for condition in metrics]
        table.append({
            "threshold": confidence, "mean_macro_frr": float(np.mean([row["macro_frr"] for row in rows])),
            "all_conditions_target_attainable": all(row["target_attainable"] for row in rows),
        })
    write_csv(work / "prediction_calibration_curve.csv", list(table[0]), table)
    confidence = select_matching_confidence(table)
    write_json(path, {
        "threshold": confidence, "selector": "merged_validation_macro_FRR_at_FAR0.001",
        "model_sha256": file_hash(work / "selected.pt"),
        "pairs_sha256": file_hash(parent / "pairs/validation.csv"),
        "test_data_used": False, "conditions": conditions, "tie_break": "higher_confidence",
        "no_additions_candidate": 1.0,
        "conditioning": conditioning,
    })
    receipt(work, work / "matching_validation/completion.json", [
        work / "matching_validation" / f"{family}_{severity}" / name
        for family, severity in conditions
        for name in ("completion.json", "metrics.json", "configuration.json")
    ] + [path, work / "prediction_calibration_curve.csv"])
    print(f"LOCKED MATCHING-SELECTED CONFIDENCE: {confidence}", flush=True)
    return confidence

def receipt(work: Path, path: Path, files: list[Path]) -> None:
    write_json(path, {"files": {str(p.resolve()): file_hash(p) for p in files}})

def verify_receipt(path: Path) -> None:
    saved = json.loads(path.read_text())
    for name, sha in saved["files"].items():
        if file_hash(Path(name)) != sha:
            raise ValueError(f"Receipt file changed: {name}")

def frr_at_far_cap(populations: list[dict]) -> tuple[np.ndarray, float]:
    far, frr, _ = macro_det(populations)
    keep = np.r_[far[1:] > far[:-1], True]
    # An unmatchable system cannot attain the target FAR; retain its actual
    # rejection rate at the largest attainable FAR, rather than drop attempts.
    return np.interp(FAR_TARGETS, far[keep], frr[keep]), float(far[-1])

def bootstrap_cap(methods: dict[str, list[dict]], populations: list[list[str]]) -> tuple[dict, dict, dict]:
    rng = np.random.default_rng(481)
    multiplicities = [
        rng.multinomial(len(fingers), np.full(len(fingers), 1 / len(fingers)), size=2000)
        for fingers in populations
    ]
    points, maxima = {}, {}
    for name, arrays in methods.items():
        points[name], maxima[name] = frr_at_far_cap(arrays)
    draws = {name: np.empty(2000, dtype=np.float64) for name in methods}
    for draw in range(2000):
        for name, arrays in methods.items():
            weighted = [{
                **db, "weights": pair_weights(multiplicities[index][draw], db["labels"],
                                             db["probe_index"], db["gallery_index"]),
            } for index, db in enumerate(arrays)]
            draws[name][draw] = frr_at_far_cap(weighted)[0][0]
    return points, draws, maxima
