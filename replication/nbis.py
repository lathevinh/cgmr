"""Paper numerical core, extracted without changing the retained definitions."""

import io

import json

import re

import subprocess

from pathlib import Path

import numpy as np

from PIL import Image

from .fingerprint_degradation import quantize

from .integrity import file_hash, publish, write_json

def parse_xyt(path: Path) -> np.ndarray:
    rows = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) != 4 or any(re.fullmatch(r"-?\d+", field) is None for field in fields):
            raise ValueError(f"Malformed XYT row in {path}: {line!r}")
        values = [int(field) for field in fields]
        if not (0 <= values[2] < 360 and 0 <= values[3] <= 100):
            raise ValueError(f"XYT angle/quality out of range: {path}")
        rows.append(values)
    return np.array(rows, dtype=np.int64).reshape(-1, 4)

class NBIS:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.mindtct = self.root / "bin/mindtct"
        self.bozorth3 = self.root / "bin/bozorth3"
        self.hashes = {p.name: file_hash(p) for p in (self.mindtct, self.bozorth3)}

    def extract(self, image: np.ndarray, destination: Path) -> dict:
        destination.mkdir(parents=True, exist_ok=True)
        stream = io.BytesIO()
        Image.fromarray(quantize(image)).save(stream, format="PNG", dpi=(500, 500))
        payload = stream.getvalue()
        png = destination / "input.png"
        publish(png, payload)
        receipt_path = destination / "receipt.json"
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt["input_sha256"] != file_hash(png) or receipt["binary_sha256"] != self.hashes["mindtct"]:
                raise ValueError(f"Extraction receipt mismatch: {destination}")
            if receipt["template_sha256"] != file_hash(destination / "template.xyt"):
                raise ValueError(f"Template checksum mismatch: {destination}")
            return receipt
        command = [str(self.mindtct), str(png.resolve()), str((destination / "template").resolve())]
        with (destination / "process.log").open("w") as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=120)
        template = destination / "template.xyt"
        points = parse_xyt(template)
        receipt = {
            "input_sha256": file_hash(png), "template_sha256": file_hash(template),
            "binary_sha256": self.hashes["mindtct"],
            "height": image.shape[0], "width": image.shape[1], "minutiae": len(points),
            "status": "matchable" if len(points) >= 10 else "unmatchable_minutiae_lt10",
            "mindtct_flags": [], "template": "template.xyt",
        }
        write_json(receipt_path, receipt)
        return receipt

    def score(self, pairs: list[tuple[Path, Path]], work: Path) -> list[int]:
        if not pairs:
            return []
        work.mkdir(parents=True, exist_ok=True)
        lines = "".join(f"{probe.resolve()}\n{gallery.resolve()}\n" for probe, gallery in pairs)
        mates = work / "mates.txt"
        publish(mates, lines.encode())
        process = subprocess.run(
            [str(self.bozorth3), "-A", "minminutiae=10", "-M", str(mates.resolve())],
            check=True, text=True, capture_output=True, timeout=max(120, len(pairs)*2),
        )
        publish(work / "stdout.txt", process.stdout.encode())
        publish(work / "stderr.txt", process.stderr.encode())
        output = process.stdout.splitlines()
        if len(output) != len(pairs) or any(re.fullmatch(r"\d+", line.strip()) is None for line in output):
            raise ValueError(f"Malformed BOZORTH3 output: {work}")
        return [int(line) for line in output]
