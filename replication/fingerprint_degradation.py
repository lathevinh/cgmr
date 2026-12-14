"""Paper numerical core, extracted without changing the retained definitions."""

from dataclasses import dataclass

import numpy as np

from numpy.typing import NDArray

from PIL import Image, ImageFilter

from .integrity import stable_seed

FloatImage = NDArray[np.float32]

FAMILIES = ("dry_like", "wet_like", "generic")

SIMULATOR_VERSION = "structured_degradation_v1"

@dataclass(frozen=True)
class Settings:
    coverage: float
    strength: float
    window: int
    blur: float
    noise: float
    contrast: float

SETTINGS = {
    "mild": Settings(0.15, 0.40, 3, 0.5, 0.015, 0.90),
    "moderate": Settings(0.30, 0.65, 3, 0.9, 0.030, 0.75),
    "severe": Settings(0.45, 0.85, 5, 1.3, 0.050, 0.60),
}

def validate_image(x: FloatImage) -> None:
    if x.dtype != np.float32 or x.ndim != 2 or min(x.shape) < 16:
        raise ValueError("Expected float32 2D image with minimum dimension >=16.")
    if not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("Image must be finite and in [0,1].")

def quantize(x: FloatImage) -> NDArray[np.uint8]:
    return np.rint(x * 255).astype(np.uint8)

def pil_float(image: Image.Image) -> FloatImage:
    return np.asarray(image, dtype=np.float32) / 255

def foreground(x: FloatImage) -> NDArray[np.bool_]:
    validate_image(x)
    blurred = pil_float(Image.fromarray(quantize(x)).filter(ImageFilter.GaussianBlur(2)))
    texture = np.abs(x - blurred)
    texture_image = np.rint(np.clip(texture * 4, 0, 1) * 255).astype(np.uint8)
    local_texture = np.asarray(
        Image.fromarray(texture_image).filter(ImageFilter.GaussianBlur(5)),
        dtype=np.float32,
    ) / (255 * 4)
    fg = local_texture > 0.008
    if np.count_nonzero(fg) < 64:
        raise ValueError("Foreground has fewer than 64 pixels.")
    return fg

def case_seed(relative: str, family: str, severity: str, seed: int) -> int:
    if "\\" in relative or relative.startswith("/") or ":" in relative:
        raise ValueError("Seed path must be a canonical relative path using '/'.")
    return stable_seed(f"{SIMULATOR_VERSION}|{seed}|{relative}|{family}|{severity}")

def degrade(
    x: FloatImage,
    relative: str,
    family: str,
    severity: str,
    seed: int,
) -> tuple[FloatImage, FloatImage]:
    validate_image(x)
    if family == "identity":
        if severity != "none":
            raise ValueError("Identity requires severity='none'.")
        return x.copy(), np.zeros_like(x)
    if family not in FAMILIES or severity not in SETTINGS:
        raise ValueError(f"Unknown condition: {family}/{severity}")
    settings = SETTINGS[severity]
    fg = foreground(x)
    rng = np.random.default_rng(case_seed(relative, family, severity, seed))
    q = Image.fromarray(quantize(x))
    if family == "generic":
        intervention = fg.astype(np.float32)
        blurred = pil_float(q.filter(ImageFilter.GaussianBlur(settings.blur)))
        candidate = (
            0.5
            + settings.contrast * (blurred - 0.5)
            + rng.normal(0, settings.noise, size=x.shape)
        )
    else:
        coarse = rng.integers(0, 256, size=(8, 8), dtype=np.uint8)
        field = Image.fromarray(coarse).resize(
            (x.shape[1], x.shape[0]), Image.Resampling.BICUBIC
        )
        field_array = pil_float(field.filter(ImageFilter.GaussianBlur(5)))
        cutoff = np.quantile(field_array[fg], 1 - settings.coverage)
        transition_width = max(np.std(field_array[fg]) * 0.5, 1 / 255)
        intervention = np.clip(
            (field_array - cutoff) / transition_width + 0.5, 0, 1
        ) * fg
        if family == "dry_like":
            eroded = pil_float(q.filter(ImageFilter.MaxFilter(settings.window)))
            candidate = eroded + settings.strength * (1 - eroded)
        else:
            thickened = pil_float(q.filter(ImageFilter.MinFilter(settings.window)))
            candidate = thickened * (1 - 0.5 * settings.strength)
    y = np.clip(x + intervention * (candidate - x), 0, 1).astype(np.float32)
    return y, intervention.astype(np.float32)

def crop_pair(
    x: FloatImage, y: FloatImage, relative: str, source_epoch: int = 0
) -> tuple[FloatImage, FloatImage, tuple[int, int]]:
    if y.shape != x.shape:
        raise ValueError("Target/input shapes differ.")
    fg = foreground(x)
    ys, xs = np.where(fg)
    rng = np.random.default_rng(
        stable_seed(f"20261110|{source_epoch}|{relative}|crop")
    )
    anchor = int(rng.integers(len(ys)))
    top = int(np.clip(ys[anchor] - 96, 0, max(0, x.shape[0] - 192)))
    left = int(np.clip(xs[anchor] - 96, 0, max(0, x.shape[1] - 192)))
    padding = ((0, max(0, 192 - x.shape[0])), (0, max(0, 192 - x.shape[1])))
    if any(size for axis in padding for size in axis):
        x = np.pad(x, padding, mode="reflect")
        y = np.pad(y, padding, mode="reflect")
    return (
        x[top : top + 192, left : left + 192].copy(),
        y[top : top + 192, left : left + 192].copy(),
        (top, left),
    )
