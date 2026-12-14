"""Paper numerical core, extracted without changing the retained definitions."""

import gzip

import io

import struct

import zipfile

from pathlib import Path

import cv2

import numpy as np

from PIL import Image, ImageDraw

from .fingerprint_degradation import FloatImage, quantize, validate_image

from .integrity import file_hash, stable_seed

VERSION = "flare_appendix_reconstruction_v1"

OPERATIONS = ("blur", "dry", "wet", "background", "digits", "lines")

CONDITIONS = OPERATIONS + ("mixed",)

MNIST_MD5 = "f68b3c2dcbeaaa9fbdd348bbdeb94873"

SPECIFICATION = {
    "version": VERSION,
    "reference": "https://arxiv.org/html/2505.03597v2#S7",
    "claim": "appendix_based_reconstruction_not_author_code_equivalence",
    "reported": {
        "blur": {"kernel": [2, 6], "sigma": [1, 5]},
        "dry": {"operator": "grayscale_dilation", "kernel": [2, 2]},
        "wet": {"operator": "grayscale_erosion", "kernel": [3, 3]},
        "background": {"source": "full_BID", "rule": "grayscale_comparison"},
        "digits": {"source": "MNIST_train", "count": [1, 5]},
        "lines": {"straight_count": [4, 10], "straight_width": [2, 5],
                  "curved_count": [3, 7], "curved_width": [3, 10]},
    },
    "locked_reconstruction_assumptions": {
        "sampling": "uniform integers inclusive; sigma uniform continuous",
        "mixed": "uniform over 57 subsets of 6 operations with at least 2 operations",
        "operation_order": list(OPERATIONS),
        "coordinates": "native image normalized to 500 dpi; no geometry change",
        "blur_even_kernel": "sample 2..6 literally; separable Gaussian, OpenCV default anchor",
        "border": "OpenCV BORDER_REFLECT_101",
        "morphology": "full image, one iteration, 8-bit grayscale",
        "background": "uniform BID *_in.jpg image, excluding segmentation masks; "
                      "grayscale resize to full input; pixelwise minimum",
        "digits": "uniform MNIST training sample; square side uniform 28..112 px capped by image; "
                  "uniform fully contained placement; black ink via minimum(1-digit/255,input)",
        "lines": "black ink; uniform endpoints/control points within image; quadratic Bezier with 64 samples",
        "severity": "no author-defined mild/moderate/severe bins; seven named conditions",
        "training_sampling_proposal": "equal frequency of seven conditions; fresh deterministic corruption each epoch",
        "pose_augmentation": "not imported from pose-estimator augmentation; original restoration schedule retained",
    },
}

class FLAREDegradation:
    def __init__(self, background_archive: Path, mnist_images: Path, expected_bid_sha256: str) -> None:
        if file_hash(background_archive) != expected_bid_sha256:
            raise ValueError("BID archive differs from frozen asset receipt.")
        if file_hash(mnist_images, "md5") != MNIST_MD5:
            raise ValueError("MNIST training image checksum mismatch.")
        with gzip.open(mnist_images, "rb") as stream:
            header = stream.read(16)
            if len(header) != 16 or struct.unpack(">IIII", header) != (2051, 60000, 28, 28):
                raise ValueError("Unexpected MNIST image header.")
            payload = stream.read()
        if len(payload) != 60000 * 28 * 28:
            raise ValueError("Unexpected MNIST image payload size.")
        self.digits = np.frombuffer(payload, dtype=np.uint8).reshape(60000, 28, 28)
        self.background_archive = background_archive
        with zipfile.ZipFile(background_archive) as archive:
            self.backgrounds = sorted(
                info.filename for info in archive.infolist()
                if not info.is_dir() and info.filename.lower().endswith("_in.jpg")
                and "__MACOSX" not in Path(info.filename).parts
            )
        if not self.backgrounds:
            raise ValueError("BID archive has no background images.")

    def background(self, rng: np.random.Generator, shape: tuple[int, int]) -> tuple[FloatImage, str]:
        name = self.backgrounds[int(rng.integers(len(self.backgrounds)))]
        with zipfile.ZipFile(self.background_archive) as archive:
            data = archive.read(name)
        with Image.open(io.BytesIO(data)) as source:
            image = source.convert("L").resize((shape[1], shape[0]), Image.Resampling.BILINEAR)
            return np.asarray(image, dtype=np.float32) / 255, name

    def degrade(self, x: FloatImage, relative: str, condition: str, seed: int) -> tuple[FloatImage, dict]:
        validate_image(x)
        if "\\" in relative or relative.startswith("/") or ":" in relative:
            raise ValueError("Expected canonical relative source path.")
        if condition == "identity":
            return x.copy(), {"condition": condition, "operations": []}
        if condition not in CONDITIONS:
            raise ValueError(f"Unknown FLARE reconstruction condition: {condition}")
        rng = np.random.default_rng(stable_seed(f"{VERSION}|{seed}|{relative}|{condition}"))
        operations = [condition]
        if condition == "mixed":
            subsets = [mask for mask in range(1, 64) if mask.bit_count() >= 2]
            mask = subsets[int(rng.integers(len(subsets)))]
            operations = [name for i, name in enumerate(OPERATIONS) if mask & (1 << i)]
        y: FloatImage = x.copy()
        records: list[dict] = []
        for operation in operations:
            record: dict = {"name": operation}
            if operation == "blur":
                size = int(rng.integers(2, 7))
                sigma = float(rng.uniform(1, 5))
                positions = np.arange(size, dtype=np.float64) - (size - 1) / 2
                kernel = np.exp(-positions ** 2 / (2 * sigma ** 2))
                kernel /= kernel.sum()
                y = cv2.sepFilter2D(y, -1, kernel, kernel, borderType=cv2.BORDER_REFLECT_101).astype(np.float32)
                record.update(kernel=size, sigma=sigma)
            elif operation in ("dry", "wet"):
                size = 2 if operation == "dry" else 3
                function = cv2.dilate if operation == "dry" else cv2.erode
                y = function(quantize(y), np.ones((size, size), np.uint8),
                             borderType=cv2.BORDER_REFLECT_101).astype(np.float32) / 255
                record["kernel"] = size
            elif operation == "background":
                background, name = self.background(rng, (y.shape[0], y.shape[1]))
                y = np.minimum(y, background)
                record["asset"] = name
            elif operation == "digits":
                placements = []
                count = int(rng.integers(1, 6))
                limit = min(112, min(y.shape))
                for _ in range(count):
                    index = int(rng.integers(len(self.digits)))
                    side = int(rng.integers(min(28, limit), limit + 1))
                    digit = Image.fromarray(self.digits[index]).resize((side, side), Image.Resampling.BILINEAR)
                    top = int(rng.integers(y.shape[0] - side + 1))
                    left = int(rng.integers(y.shape[1] - side + 1))
                    ink = 1 - np.asarray(digit, dtype=np.float32) / 255
                    y[top:top + side, left:left + side] = np.minimum(y[top:top + side, left:left + side], ink)
                    placements.append({"mnist_index": index, "side": side, "top": top, "left": left})
                record["placements"] = placements
            elif operation == "lines":
                canvas = Image.fromarray(quantize(y))
                draw = ImageDraw.Draw(canvas)
                paths = []
                for curved, count, low, high in (
                    (False, int(rng.integers(4, 11)), 2, 5),
                    (True, int(rng.integers(3, 8)), 3, 10),
                ):
                    for _ in range(count):
                        points = rng.uniform([0, 0], [y.shape[1] - 1, y.shape[0] - 1], size=(3 if curved else 2, 2))
                        width = int(rng.integers(low, high + 1))
                        if curved:
                            t = np.linspace(0, 1, 64)[:, None]
                            path = (1 - t) ** 2 * points[0] + 2 * (1 - t) * t * points[1] + t ** 2 * points[2]
                        else:
                            path = points
                        draw.line([(round(float(a)), round(float(b))) for a, b in path], fill=0, width=width)
                        paths.append({"curved": curved, "width": width, "points": points.tolist()})
                y = np.asarray(canvas, dtype=np.float32) / 255
                record["paths"] = paths
            records.append(record)
        y = np.ascontiguousarray(np.clip(y, 0, 1), dtype=np.float32)
        validate_image(y)
        return y, {"condition": condition, "operations": records}
