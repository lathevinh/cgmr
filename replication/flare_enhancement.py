"""Paper numerical core, extracted without changing the retained definitions."""

import importlib

import json

import sys

from pathlib import Path

from unittest.mock import patch

import cv2

import numpy as np

import torch

import yaml

from .fingerprint_degradation import quantize

from .guides import state_digest

from .integrity import file_hash

SOURCE_COMMIT = "ee735b03669aa0d9e086b50c7d9b1771913a2ba4"

WEIGHT_HASHES = {
    "unetenh.pth": "7d5eae86bccd6d665b472b065788dea78016bda8859f1c004eb33184b6897a9a",
    "priorenh.pth": "e80c3a94de035b156028f44c3b49ec8f1c6ff9513efc5448f96676d7b7464d43",
    "Prior.ckpt": "7516a0b8e7997c163bffef3fc7c43121439f73b49b91e864beafe7b2abf47088",
}

METHODS = ("flare_unetenh", "flare_priorenh")

def official_network(source: Path, dependencies: Path):
    for directory in (dependencies, source):
        if str(directory.resolve()) not in sys.path:
            sys.path.insert(0, str(directory.resolve()))
    network = importlib.import_module("model.network")
    origin = network.__file__
    if origin is None or Path(origin).resolve() != (source / "model/network.py").resolve():
        raise ValueError("Official FLARE model namespace loaded from a different source.")
    return network

def preprocess(pixels: np.ndarray, method: str) -> tuple[np.ndarray, tuple[int, int]]:
    height, width = pixels.shape
    if method == "flare_unetenh":
        pixels = cv2.resize(pixels, (int(np.ceil(width / 16) * 16), int(np.ceil(height / 16) * 16)))
    elif method == "flare_priorenh":
        size = max(height, width)
        pixels = cv2.copyMakeBorder(pixels, 0, size-height, 0, size-width, cv2.BORDER_CONSTANT, value=255)
        pixels = cv2.resize(pixels, (512, 512))
    else:
        raise ValueError(f"Unknown FLARE enhancement method: {method}")
    return (pixels.astype(np.float32)-127.5)/127.5, (height, width)

def postprocess(prediction: np.ndarray, shape: tuple[int, int], method: str) -> np.ndarray:
    height, width = shape
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite FLARE enhancement prediction.")
    if method == "flare_unetenh":
        if prediction.min() < 0 or prediction.max() > 1:
            raise ValueError("UNetEnh sigmoid prediction outside [0,1].")
        pixels = (prediction*255).astype(np.uint8)
        return cv2.resize(pixels, (width, height))
    if method == "flare_priorenh":
        pixels = ((np.clip(prediction, -1, 1)+1)*127.5).astype(np.uint8)
        size = max(shape)
        return cv2.resize(pixels, (size, size))[:height, :width]
    raise ValueError(f"Unknown FLARE enhancement method: {method}")

class FLAREEnhancer:
    def __init__(
        self, method: str, source: Path, weights: Path, dependencies: Path, device: str = "cuda",
    ) -> None:
        if method not in METHODS:
            raise ValueError(f"Unknown FLARE enhancer: {method}")
        self.method = method
        self.device = device
        for name, expected in WEIGHT_HASHES.items():
            if file_hash(weights / name) != expected:
                raise ValueError(f"Official pretrained weight changed: {name}")
        network = official_network(source, dependencies)
        misc = importlib.import_module("utils.misc")
        safe_load = torch.load

        def load(*args, **kwargs):
            kwargs["weights_only"] = True
            with torch.serialization.safe_globals([
                np.core.multiarray.scalar, np.dtype, type(np.dtype(np.float64)),
            ]):
                return safe_load(*args, **kwargs)

        # The official prior constructor loads its checkpoint internally.
        # Limit that load to tensors and known NumPy scalar metadata as well.
        with patch("torch.load", side_effect=load):
            if method == "flare_unetenh":
                self.model = network.SqueezeUNet(input_channels=1, num_classes=2, pre_enh=False)
                misc.load_model(self.model, str(weights / "unetenh.pth"))
            else:
                configuration = yaml.safe_load((source / "pretrained_model/priorenh/vq.yaml").read_text())
                self.model = network.VQFPEnhancer_PCNN(
                    configuration["hdconfig"], configuration["ldconfig"],
                    n_embed=configuration["n_codebook"], embed_dim=configuration["embed_dim"],
                    pcn_embed=configuration["pcn_embed"], ckpt_path=str(weights / "Prior.ckpt"),
                    pre_enh=False,
                )
                misc.load_model(self.model, str(weights / "priorenh.pth"))
        self.model.to(device).eval().requires_grad_(False)
        self.digest = state_digest(self.model)
        self.configuration = {
            "method": method, "source_commit": SOURCE_COMMIT,
            "source_files": {
                str(p.relative_to(source)): file_hash(p)
                for p in sorted(source.rglob("*"))
                if p.is_file() and (p.suffix in (".py", ".yaml") or p.name == "requirements.txt")
            },
            "weights": WEIGHT_HASHES, "state_digest": self.digest,
            "pre_enh": False, "prior_fusion_weight": 0.5,
            "input_quantization": "protocol_round_even_uint8_before_official_resize",
            "output_quantization": "official_uint8_truncation_before_official_inverse_resize",
            "runtime": {"torch": torch.__version__, "opencv": cv2.__version__},
        }
        json.dumps(self.configuration, allow_nan=False)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        array, shape = preprocess(quantize(image), self.method)
        tensor = torch.from_numpy(array)[None, None].to(self.device)
        with torch.no_grad():
            if self.method == "flare_unetenh":
                prediction = self.model(tensor)[0, 0].cpu().numpy()
            else:
                prediction = self.model.enhance(tensor, w=0.5)[0, 0].cpu().numpy()
        pixels = postprocess(prediction, shape, self.method)
        return pixels.astype(np.float32)/255

    def verify_frozen(self) -> None:
        if state_digest(self.model) != self.digest:
            raise ValueError("FLARE pretrained state changed during evaluation.")
