import json
import math

from replication.data import read_manifest
from replication.minutiae_experiment import verify_receipt

from .common import REPO


def check(actual: float, expected: float, description: str) -> None:
    if not math.isfinite(actual) or abs(actual - expected) > 0.0051:
        raise ValueError(f"{description}: actual {actual:.8f}, paper {expected:.8f}.")


def verify_results(args) -> None:
    if args.fvc_run is None and args.sd302_run is None:
        raise ValueError("Supply --fvc-run and/or --sd302-run.")
    expected = json.loads((REPO / "protocol/expected-results.json").read_text())
    checks = 0
    if args.fvc_run:
        for split, conditions in expected["fvc"].items():
            for condition, methods in conditions.items():
                group = condition if condition in ("all_conditions", "degraded_only") else None
                folder = args.fvc_run / "analysis" / split / ("condition_means" if group else condition)
                verify_receipt(folder / "completion.json")
                rows = read_manifest(folder / "common_far.csv")
                for method, value in methods.items():
                    row = next(r for r in rows if r["method"] == method
                               and (r["group"] == group if group else float(r["far_target"]) == 0.001))
                    actual = 100 * float(row["mean_macro_frr" if group else "macro_frr"])
                    check(actual, value, f"FVC {split}/{condition}/{method} FRR%")
                    checks += 1
        for split, groups in expected["consensus_ablation"].items():
            folder = args.fvc_run / "analysis" / split / "condition_means"
            points = read_manifest(folder / "common_far.csv")
            if any(r["method"] == "CGMR_D" for r in points):
                contrasts = read_manifest(folder / "paired_contrasts.csv")
                for group, reference in groups.items():
                    point = next(r for r in points if r["group"] == group and r["method"] == "CGMR_D")
                    check(100 * float(point["mean_macro_frr"]), reference["D"], f"{split}/{group} D FRR%")
                    row = next(r for r in contrasts if r["group"] == group
                               and {r["a"], r["b"]} == {"CGMR_C", "CGMR_D"})
                    sign = 1 if row["a"] == "CGMR_D" else -1
                    check(sign * float(row["delta_frr_pp"]), reference["reduction_pp"], f"{split}/{group} D-C")
                    interval = sorted(sign * float(row[key]) for key in ("ci95_low_pp", "ci95_high_pp"))
                    for actual, value in zip(interval, reference["ci95"]):
                        check(actual, value, f"{split}/{group} D-C CI")
                    checks += 4
    if args.sd302_run:
        folder = args.sd302_run / "analysis"
        verify_receipt(folder / "completion.json")
        rows = read_manifest(folder / "recognition.csv")
        for reference in expected["sd302b"]:
            row = next(r for r in rows if r["method"] == reference["method"]
                       and float(r["far"]) == reference["far"])
            for key in ("frr_percent", "rank_1_percent", "ci95_low_percent", "ci95_high_percent"):
                check(float(row[key]), reference[key], f"SD302b {row['method']} FAR {row['far']} {key}")
                checks += 1
    print(f"{checks} paper values match within 0.0051 percentage points.")
