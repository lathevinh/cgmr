"""Paper numerical core, extracted without changing the retained definitions."""

import json

from itertools import combinations

from pathlib import Path

import numpy as np

from .data import read_manifest

from .integrity import file_hash, write_csv, write_json

from .minutiae_experiment import receipt, verify_receipt

def summarize_conditions(work: Path, split: str, conditions: list[str]) -> None:
    if (len(conditions) != len(set(conditions)) or conditions.count("identity_none") != 1
            or len(conditions) < 2):
        raise ValueError("Aggregate requires unique conditions, one identity and degraded conditions.")
    records, samples = {}, {}
    design = None
    methods = None
    for condition in conditions:
        unit = work / "analysis" / split / condition
        verify_receipt(unit / "completion.json")
        current_design = json.loads((unit / "bootstrap_design.json").read_text())
        if (current_design["draws"] != 2000 or current_design["seed"] != 481
                or (design is not None and current_design != design)):
            raise ValueError("Cross-condition paired bootstrap designs differ.")
        design = current_design
        rows = [row for row in read_manifest(unit / "common_far.csv")
                if float(row["far_target"]) == 0.001]
        current_methods = [row["method"] for row in rows]
        if (not current_methods or len(current_methods) != len(set(current_methods))
                or (methods is not None and current_methods != methods)):
            raise ValueError("Cross-condition methods differ.")
        methods = current_methods
        draws = read_manifest(unit / "paired_draws.csv")
        if len(draws) != 2000 or list(draws[0]) != methods:
            raise ValueError("Invalid cross-condition draw dimensions.")
        values = np.array([[float(row[method]) for method in methods] for row in draws])
        points = np.array([float(row["macro_frr"]) for row in rows])
        if (not np.isfinite(values).all() or np.any((values < 0) | (values > 1))
                or not np.isfinite(points).all() or np.any((points < 0) | (points > 1))):
            raise ValueError("Nonfinite or out-of-range aggregate FRR.")
        records[condition] = rows
        samples[condition] = values
    if methods is None:
        raise ValueError("No aggregate methods.")
    output = work / "analysis" / split / "condition_means"
    metrics, contrasts = [], []
    groups = {"all_conditions": conditions,
              "degraded_only": [name for name in conditions if name != "identity_none"]}
    for group, names in groups.items():
        # Draw indices share the same fingers across every condition, not independent samples.
        means = np.mean([samples[name] for name in names], axis=0)
        points = np.mean([[float(row["macro_frr"]) for row in records[name]] for name in names], axis=0)
        for index, method in enumerate(methods):
            low, high = np.percentile(100 * means[:, index], [2.5, 97.5])
            attainable = all(records[name][index]["target_attainable"] == "True" for name in names)
            if not attainable:
                print(f"WARNING: aggregate {split}/{group}/{method} includes unattainable FAR; "
                      "all attempts retained at the largest attainable FAR.", flush=True)
            metrics.append({
                "group": group, "conditions": len(names), "method": method, "far_target": 0.001,
                "mean_macro_frr": float(points[index]), "ci95_low_percent": float(low),
                "ci95_high_percent": float(high), "all_conditions_target_attainable": attainable,
                "draws": 2000, "seed": 481,
            })
        for a, b in combinations(range(len(methods)), 2):
            low, high = np.percentile(100 * (means[:, a] - means[:, b]), [2.5, 97.5])
            contrasts.append({
                "group": group, "conditions": len(names), "a": methods[a], "b": methods[b],
                "far": 0.001, "delta_frr_pp": float(100 * (points[a] - points[b])),
                "ci95_low_pp": float(low), "ci95_high_pp": float(high),
                "draws": 2000, "seed": 481, "multiple_testing_control": False,
            })
    write_csv(output / "common_far.csv", list(metrics[0]), metrics)
    write_csv(output / "paired_contrasts.csv", list(contrasts[0]), contrasts)
    write_json(output / "configuration.json", {
        "groups": groups, "bootstrap_design": design,
        "averaging": "equal-condition mean of equal-DB all-attempt FRR at FAR0.001",
        "confidence_intervals": "percentile of draw-wise means and paired differences, not mean CI bounds",
        "conditional_on_selected_models": True, "training_seeds": 1, "multiple_testing_control": False,
        "conditions_not_resampled": True,
        "sources": {name: file_hash(work / "analysis" / split / name / "completion.json")
                    for name in conditions},
    })
    receipt(work, output / "completion.json",
            [output / name for name in ("common_far.csv", "paired_contrasts.csv", "configuration.json")])
