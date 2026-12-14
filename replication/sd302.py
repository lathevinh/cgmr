"""Paper numerical core, extracted without changing the retained definitions."""

from concurrent.futures import ThreadPoolExecutor

from itertools import combinations

from pathlib import Path

import numpy as np

from .checkpoint import replace_json

from .data import read_manifest

from .integrity import file_hash, write_csv, write_json

from .minutiae_experiment import receipt, verify_receipt

from .nbis import NBIS

from .statistics import interpolate_frr

TRACKS = ("masked", "unmasked")

METHODS = ("raw", "flare_unetenh", "flare_priorenh", "CGMR_C")

def match(work: Path, probes: list[dict], galleries: list[dict], nbis: NBIS, workers: int,
          tracks: tuple[str, ...] = TRACKS) -> None:
    gallery_dir = work / "templates/gallery"
    gallery_counts = {row["record"]: int(row["minutiae"]) for row in read_manifest(gallery_dir / "counts.csv")}
    for track in tracks:
        for method in METHODS:
            output = work / "evaluation" / track / method
            if (output / "completion.json").exists():
                verify_receipt(output / "completion.json")
                continue
            probe_dir = work / "templates" / track / method
            counts = {row["record"]: int(row["minutiae"]) for row in read_manifest(probe_dir / "counts.csv")}
            def chunk(start: int) -> Path:
                directory = output / "chunks" / str(start)
                if (directory / "completion.json").exists():
                    verify_receipt(directory / "completion.json")
                    return directory / "scores.npy"
                selected = probes[start:start + 4]
                scores = np.zeros((len(selected), len(galleries)), dtype=np.int32)
                positions, pairs = [], []
                for i, probe in enumerate(selected):
                    for j, gallery in enumerate(galleries):
                        if counts[probe["record"]] >= 10 and gallery_counts[gallery["record"]] >= 10:
                            positions.append((i, j))
                            pairs.append((probe_dir / f"{probe['record']}.xyt",
                                          gallery_dir / f"{gallery['record']}.xyt"))
                values = nbis.score(pairs, directory / "nbis")
                for (i, j), value in zip(positions, values):
                    scores[i, j] = value
                directory.mkdir(parents=True, exist_ok=True)
                np.save(directory / "scores.npy", scores, allow_pickle=False)
                receipt(work, directory / "completion.json", [directory / "scores.npy"])
                return directory / "scores.npy"
            starts = range(0, len(probes), 4)
            paths = []
            with ThreadPoolExecutor(max_workers=workers) as executor:
                for index, path in enumerate(executor.map(chunk, starts)):
                    paths.append(path)
                    completed = min((index + 1) * 4, len(probes))
                    replace_json(work / "status.json", {
                        "phase": "matching", "track": track, "method": method,
                        "probes_completed": completed, "probes": len(probes),
                    })
                    if (index + 1) % 25 == 0:
                        print(f"SD302 MATCH {track}/{method}: {completed}/{len(probes)}", flush=True)
            np.save(output / "scores.npy", np.concatenate([np.load(path, allow_pickle=False) for path in paths]))
            write_json(output / "configuration.json", {
                "track": track, "method": method, "score_shape": [len(probes), len(galleries)],
                "probe_manifest_sha256": file_hash(work / "preparation/probes.csv"),
                "gallery_manifest_sha256": file_hash(work / "preparation/gallery.csv"),
                "probe_templates_sha256": file_hash(probe_dir / "completion.json"),
                "gallery_templates_sha256": file_hash(gallery_dir / "completion.json"),
                "minimum_minutiae": 10, "unmatchable_score": 0,
                "interpretation": "unmatchable attempts retained; acceptance also requires matchability",
            })
            receipt(work, output / "completion.json", [output / "scores.npy", output / "configuration.json"])

def histogram_metrics(scores: np.ndarray, probe_counts: np.ndarray, gallery_counts: np.ndarray,
                      genuine_index: np.ndarray, clusters: np.ndarray, multiplicities: np.ndarray,
                      target_far: float = 0.001) -> dict:
    if not np.isfinite(target_far) or not 0 < target_far < 1:
        raise ValueError("Target FAR must be finite and strictly between zero and one.")
    if (scores.shape != (len(probe_counts), len(gallery_counts))
            or not np.issubdtype(scores.dtype, np.integer) or np.any(scores < 0)):
        raise ValueError("Invalid recognition score matrix.")
    valid = (probe_counts[:, None] >= 10) & (gallery_counts[None, :] >= 10)
    labels = np.arange(len(gallery_counts))[None, :] == genuine_index[:, None]
    maximum = int(scores.max())
    subjects = multiplicities.shape[1]
    histograms = []
    denominators = []
    for genuine in (False, True):
        histogram = np.zeros((subjects, maximum + 2), dtype=np.float64)
        denominator = np.zeros(subjects)
        for subject in range(subjects):
            selected = clusters == subject
            keep = valid[selected] & (labels[selected] == genuine)
            histogram[subject] = np.bincount(scores[selected][keep], minlength=maximum + 2)
            denominator[subject] = selected.sum() * (1 if genuine else len(gallery_counts) - 1)
        histograms.append(histogram)
        denominators.append(denominator)
    weights = np.concatenate([np.ones((1, subjects)), multiplicities], axis=0)
    rates = []
    for histogram, denominator in zip(histograms, denominators):
        numerator = np.cumsum((weights @ histogram)[:, ::-1], axis=1)[:, ::-1]
        total = (weights @ denominator)[:, None]
        rates.append(np.divide(numerator, total, out=np.full_like(numerator, np.nan), where=total > 0))
    fars, frrs = rates[0], 1 - rates[1]
    values = []
    for far, frr in zip(fars[:, ::-1], frrs[:, ::-1]):
        if not np.isfinite(far).all() or not np.isfinite(frr).all() or far[-1] < target_far:
            values.append(np.nan)
        else:
            values.append(float(interpolate_frr(far, frr, np.array([target_far]))[0]))
    genuine_scores = scores[np.arange(len(scores)), genuine_index]
    ranks = (scores >= genuine_scores[:, None]).sum(axis=1)
    genuine_valid = (valid[np.arange(len(scores)), genuine_index] & (genuine_scores > 0)
                     & (scores.max(axis=1) > scores.min(axis=1)))
    ranks[~genuine_valid] = max(len(gallery_counts) + 1, 11)
    rank_counts = np.bincount(ranks, minlength=max(len(gallery_counts) + 2, 12))
    rank_metrics = {}
    for limit in (1, 5, 10):
        per_subject = np.bincount(clusters, weights=(ranks <= limit).astype(float), minlength=subjects)
        totals = np.bincount(clusters, minlength=subjects)
        numerator, denominator = weights @ per_subject, weights @ totals
        estimates = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
        rank_metrics[f"rank_{limit}"] = estimates
    return {
        "frr": np.array(values), "far": fars[0, ::-1], "curve_frr": frrs[0, ::-1],
        "thresholds": np.arange(maximum + 1, -1, -1), "rank": rank_metrics,
        "cmc": np.cumsum(rank_counts[1:len(gallery_counts) + 1]) / len(scores),
        "probe_failure_rate": float(np.mean(probe_counts < 10)),
        "gallery_failure_rate": float(np.mean(gallery_counts < 10)),
        "median_probe_minutiae": float(np.median(probe_counts)),
    }

def analyze(work: Path, probes: list[dict], galleries: list[dict],
            tracks: tuple[str, ...] = TRACKS, target_far: float = 0.001,
            output: Path | None = None) -> None:
    output = work / "analysis" if output is None else output
    if (output / "completion.json").exists():
        verify_receipt(output / "completion.json")
        return
    subjects = sorted({row["subject"] for row in probes})
    clusters = np.array([subjects.index(row["subject"]) for row in probes])
    gallery_keys = [(row["subject"], int(row["finger"])) for row in galleries]
    genuine = np.array([gallery_keys.index((row["subject"], int(row["finger"]))) for row in probes])
    multiplicities = np.random.default_rng(481).multinomial(
        len(subjects), np.full(len(subjects), 1 / len(subjects)), size=2000,
    )
    gallery_counts = {row["record"]: int(row["minutiae"])
                      for row in read_manifest(work / "templates/gallery/counts.csv")}
    gc_array = np.array([gallery_counts[row["record"]] for row in galleries])
    rows, contrasts = [], []
    for track in tracks:
        results = {}
        for method in METHODS:
            replace_json(work / "status.json", {"phase": "bootstrap", "track": track, "method": method})
            directory = work / "evaluation" / track / method
            verify_receipt(directory / "completion.json")
            counts = {row["record"]: int(row["minutiae"])
                      for row in read_manifest(work / "templates" / track / method / "counts.csv")}
            result = histogram_metrics(
                np.load(directory / "scores.npy", allow_pickle=False),
                np.array([counts[row["record"]] for row in probes]), gc_array, genuine, clusters, multiplicities,
                target_far,
            )
            results[method] = result["frr"]
            draws = result["frr"][1:]
            good = np.isfinite(draws)
            interval = np.percentile(100 * draws[good], [2.5, 97.5]) if good.any() else (None, None)
            row = {
                "track": track, "method": method, "far": target_far,
                "frr_percent": 100 * result["frr"][0] if np.isfinite(result["frr"][0]) else "",
                "ci95_low_percent": interval[0], "ci95_high_percent": interval[1],
                "target_attainable": bool(np.isfinite(result["frr"][0])),
                "invalid_bootstrap_draws": int((~good).sum()),
                **{name: result[name] for name in ("probe_failure_rate", "gallery_failure_rate", "median_probe_minutiae")},
            }
            for name, estimates in result["rank"].items():
                row[f"{name}_percent"] = 100 * estimates[0]
                low, high = np.percentile(100 * estimates[1:], [2.5, 97.5])
                row[f"{name}_ci95_low_percent"], row[f"{name}_ci95_high_percent"] = low, high
            rows.append(row)
            draw_file = output / track / f"{method}_draws.npy"
            draw_file.parent.mkdir(parents=True, exist_ok=True)
            np.save(draw_file, result["frr"], allow_pickle=False)
            write_csv(output / track / f"{method}_det.csv", ["threshold", "far", "frr"], (
                {"threshold": int(t), "far": float(a), "frr": float(b)}
                for t, a, b in zip(result["thresholds"], result["far"], result["curve_frr"])
            ))
            write_csv(output / track / f"{method}_cmc.csv", ["rank", "identification_rate"], (
                {"rank": rank, "identification_rate": float(value)}
                for rank, value in enumerate(result["cmc"], start=1)
            ))
        for a, b in combinations(METHODS, 2):
            differences = 100 * (results[a] - results[b])
            valid = np.isfinite(differences[1:])
            interval = np.percentile(differences[1:][valid], [2.5, 97.5]) if valid.any() else (None, None)
            contrasts.append({
                "track": track, "a": a, "b": b,
                "delta_frr_pp": differences[0] if np.isfinite(differences[0]) else "",
                "ci95_low_pp": interval[0], "ci95_high_pp": interval[1],
                "invalid_bootstrap_draws": int((~valid).sum()), "multiple_testing_control": False,
            })
    write_csv(output / "recognition.csv", list(rows[0]), rows)
    write_csv(output / "paired_contrasts.csv", list(contrasts[0]), contrasts)
    write_json(output / "bootstrap.json", {
        "draws": 2000, "seed": 481, "subjects": len(subjects),
        "resampling": "paired participant clusters for probes; fixed gallery",
        "same_draws_across_methods_and_tracks": True, "sd302_model_selection": False,
        "ties": "pessimistic rank; zero/invalid genuine scores cannot identify",
        "target_far": target_far,
    })
    receipt(work, output / "completion.json", [
        path for path in output.rglob("*") if path.is_file() and path.name != "completion.json"
    ])
