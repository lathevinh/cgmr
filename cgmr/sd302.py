from pathlib import Path

import numpy as np
import torch
from PIL import Image

from replication.integrity import file_hash, write_csv
from replication.minutiae_experiment import receipt, verify_receipt
from replication.runtime import configure
from replication.sd302 import METHODS, match
from replication.sd302b import ARCHIVE_SHA256, analyze_endpoints, benchmark, prepare

from .common import Processor, nbis_at, output_root, protocol, verify_models


def evaluate_sd302(args) -> None:
    configure()
    work = output_root(args.out, [args.sd302_archive, args.models, args.nbis])
    nbis = nbis_at(args.nbis)
    if file_hash(args.sd302_archive) != ARCHIVE_SHA256:
        raise ValueError("Official SD302b archive hash differs from the paper release.")
    if args.sd302_archive.name != "sd302b.zip":
        raise ValueError("Keep the official archive filename sd302b.zip.")
    protocol(work, {
        "experiment": "SD302b_plain_to_rolled", "methods": METHODS, "device": args.device,
        "nbis": nbis.hashes, "archive_sha256": ARCHIVE_SHA256,
        "model_manifest": verify_models(args.models),
        "thresholds": {"CGMR_C": 0.2}, "training_updates": 0,
    })
    probes, galleries = prepare(args.sd302_archive.parent, work)
    if args.prepare_only:
        print(f"SD302b prepared: {len(probes)} probes, {len(galleries)} galleries.", flush=True)
        return
    groups = [("gallery", "raw", galleries)] + [(f"plain/{method}", method, probes) for method in METHODS]
    for group, method, rows in groups:
        output = work / "templates" / group
        if (output / "completion.json").exists():
            verify_receipt(output / "completion.json")
            continue
        processor = Processor(method, args.models, args.flare_source, args.device)
        counts = []
        for index, row in enumerate(rows):
            with Image.open(row["path"]) as source:
                image = np.asarray(source).astype(np.float32) / 255
            count = processor.extract(image, output / f"{row['record']}.xyt", nbis)
            counts.append({"record": row["record"], "minutiae": count})
            if (index + 1) % 100 == 0:
                print(f"SD302b/{group}: {index+1}/{len(rows)}", flush=True)
        processor.verify()
        del processor
        torch.cuda.empty_cache()
        write_csv(output / "counts.csv", ["record", "minutiae"], counts)
        receipt(work, output / "completion.json", [output / "counts.csv", *sorted(output.glob("*.xyt"))])
    benchmark(work, probes, galleries, nbis, args.workers)
    match(work, probes, galleries, nbis, args.workers, ("plain",))
    analyze_endpoints(work, probes, galleries)
    verify_models(args.models)
    print(f"SD302b complete: {work / 'analysis'}", flush=True)
