import argparse
from pathlib import Path

from .common import REPO, verify_models


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the CGMR paper without uploading fingerprint data.")
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("verify-models", help="Verify all five paper checkpoints by SHA-256.")
    verify.add_argument("--models", type=Path, default=REPO / "models")
    results = sub.add_parser("verify-results", help="Compare completed aggregate outputs with paper values.")
    results.add_argument("--fvc-run", type=Path)
    results.add_argument("--sd302-run", type=Path)
    prep = sub.add_parser("prepare-fvc", help="Build the exact FVC corpus manifest, splits and pair lists.")
    source = prep.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--fvc-root", type=Path)
    prep.add_argument("--out", type=Path, required=True)
    fvc = sub.add_parser("evaluate-fvc", help="Evaluate Raw, FLARE and CGMR; optionally the CGMR ablation.")
    training = sub.add_parser("train-fvc", help="Retrain either paper CGMR arm for the full 50-epoch budget.")
    sd = sub.add_parser("evaluate-sd302", help="Evaluate frozen FVC-trained CGMR on SD302b R+S to U.")
    for command in (fvc, training):
        command.add_argument("--prepared", type=Path, required=True)
        command.add_argument("--bid", type=Path, required=True)
        command.add_argument("--mnist", type=Path, required=True)
    for command in (fvc, training, sd):
        command.add_argument("--nbis", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--workers", type=int, default=4)
    for command in (fvc, sd):
        command.add_argument("--models", type=Path, default=REPO / "models")
        command.add_argument("--flare-source", type=Path, default=REPO / "third_party/flare")
        command.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    fvc.add_argument("--include-reference", action="store_true", help="Also evaluate CGMR_D for consensus ablation.")
    fvc.add_argument("--trained-cgmr-root", type=Path,
                     help="Use a locally retrained arm and its validation-selected confidence.")
    training.add_argument("--arm", choices=("consensus", "reference"), required=True)
    sd.add_argument("--sd302-archive", type=Path, required=True)
    sd.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if hasattr(args, "workers") and not 1 <= args.workers <= 8:
        parser.error("--workers must be between 1 and 8.")
    if args.command == "verify-models":
        verify_models(args.models)
        print("All five paper checkpoints match their SHA-256 hashes.")
    elif args.command == "verify-results":
        from .verify import verify_results
        verify_results(args)
    elif args.command == "prepare-fvc":
        from .fvc import prepare_fvc
        prepare_fvc(args)
    elif args.command == "evaluate-fvc":
        from .fvc import evaluate_fvc
        evaluate_fvc(args)
    elif args.command == "train-fvc":
        from .fvc import train_fvc
        train_fvc(args)
    else:
        from .sd302 import evaluate_sd302
        evaluate_sd302(args)
