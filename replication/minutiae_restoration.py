"""Paper numerical core, extracted without changing the retained definitions."""

import math

from typing import Literal

import cv2

import numpy as np

import torch

from numpy.typing import NDArray

from scipy.optimize import linear_sum_assignment

from scipy.spatial import cKDTree

from torch import Tensor, nn

from torch.nn import functional as F

Points = NDArray[np.float32]

STRIDE = 4

Conditioning = Literal["hard", "image_only", "soft_quality"]

SupervisionVariant = Literal["reference_partial", "consensus_full", "reference_full"]

def image_points(xyt: NDArray, shape: tuple[int, int]) -> Points:
    height, width = shape
    points = np.asarray(xyt, dtype=np.float32).reshape(-1, 4).copy()
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite minutiae.")
    points[:, 1] = height - points[:, 1]
    points[:, 2] = (-points[:, 2]) % 360
    if (np.any(points[:, 0] < 0) or np.any(points[:, 0] >= width)
            or np.any(points[:, 1] < 0) or np.any(points[:, 1] >= height)
            or np.any(points[:, 3] < 0) or np.any(points[:, 3] > 100)):
        raise ValueError("Minutiae outside image or quality range.")
    return points

def nist_points(points: Points, shape: tuple[int, int]) -> NDArray[np.int64]:
    height, width = shape
    points = np.asarray(points, dtype=np.float32).reshape(-1, 4)
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite predicted minutiae.")
    if (np.any(points[:, :2] < 0) or np.any(points[:, 0] >= width)
            or np.any(points[:, 1] >= height)
            or np.any(points[:, 3] < 0) or np.any(points[:, 3] > 100)):
        raise ValueError("Invalid predicted minutiae coordinates or quality.")
    result = np.rint(points).astype(np.int64)
    result[:, 0] = np.minimum(result[:, 0], width - 1)
    result[:, 1] = height - np.minimum(result[:, 1], height - 1)
    result[:, 2] = np.rint(-points[:, 2]).astype(np.int64) % 360
    return result

def angle_distance(a: NDArray, b: NDArray) -> NDArray:
    return np.abs((a - b + 180) % 360 - 180)

def correspondences(
    source: Points, target: Points, distance: float = 10, angle: float = 20,
) -> NDArray[np.int64]:
    """One-to-one matching after the points are in a shared coordinate frame."""
    if distance <= 0 or not 0 < angle <= 180:
        raise ValueError("Invalid correspondence tolerance.")
    if len(source) == 0 or len(target) == 0:
        return np.empty((0, 2), dtype=np.int64)
    spatial = np.linalg.norm(source[:, None, :2] - target[None, :, :2], axis=2)
    angular = angle_distance(source[:, None, 2], target[None, :, 2])
    valid = (spatial <= distance) & (angular <= angle)
    cost = np.where(valid, spatial / distance + angular / angle, 1e6)
    rows, columns = linear_sum_assignment(cost)
    keep = valid[rows, columns]
    return np.column_stack((rows[keep], columns[keep])).astype(np.int64)

def register_minutiae(source: Points, target: Points) -> NDArray[np.int64]:
    """Oriented-anchor hypotheses, then robust similarity refinement."""
    if min(len(source), len(target)) < 8:
        return np.empty((0, 2), dtype=np.int64)
    sa = np.argsort(-source[:, 3], kind="stable")[:24]
    ta = np.argsort(-target[:, 3], kind="stable")[:24]
    si, ti = np.meshgrid(sa, ta, indexing="ij")
    rotations = (target[ti.ravel(), 2] - source[si.ravel(), 2]) % 360
    radians = np.deg2rad(rotations)
    matrices = np.stack((np.cos(radians), -np.sin(radians),
                         np.sin(radians), np.cos(radians)), axis=1).reshape(-1, 2, 2)
    offsets = target[ti.ravel(), :2] - np.einsum(
        "hij,hj->hi", matrices, source[si.ravel(), :2],
    )
    moved = np.einsum("hij,nj->hni", matrices, source[:, :2]) + offsets[:, None]
    distances, neighbors = cKDTree(target[:, :2]).query(moved)
    angular = angle_distance(source[None, :, 2] + rotations[:, None], target[neighbors, 2])
    valid = (distances <= 10) & (angular <= 20)
    counts = np.array([len(np.unique(neighbors[i, valid[i]])) for i in range(len(valid))])
    best = int(np.argmax(counts))
    transformed = source.copy()
    transformed[:, :2] = moved[best]
    transformed[:, 2] = (source[:, 2] + rotations[best]) % 360
    matches = correspondences(transformed, target)
    if len(matches) < max(8, math.ceil(0.2 * min(len(source), len(target)))):
        return np.empty((0, 2), dtype=np.int64)
    matrix, inliers = cv2.estimateAffinePartial2D(
        source[matches[:, 0], :2], target[matches[:, 1], :2],
        method=cv2.RANSAC, ransacReprojThreshold=5, maxIters=1000,
    )
    if matrix is None or inliers is None or int(inliers.sum()) < 8:
        return np.empty((0, 2), dtype=np.int64)
    scale = float(np.linalg.norm(matrix[:, 0]))
    if not 0.85 <= scale <= 1.15:
        return np.empty((0, 2), dtype=np.int64)
    transformed[:, :2] = source[:, :2] @ matrix[:, :2].T + matrix[:, 2]
    rotation = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
    transformed[:, 2] = (source[:, 2] + rotation) % 360
    matches = correspondences(transformed, target)
    if len(matches) < max(8, math.ceil(0.2 * min(len(source), len(target)))):
        return np.empty((0, 2), dtype=np.int64)
    return matches

def anchor_input(
    image: NDArray[np.float32], points: Points, threshold: int, soft: bool = False,
) -> Tensor:
    if not 0 <= threshold <= 101:
        raise ValueError("Invalid anchor threshold.")
    height, width = image.shape
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError("Invalid input image.")
    maps = np.zeros((5, height, width), dtype=np.float32)
    maps[0] = 2 * image - 1
    for x, y, theta, quality in points[points[:, 3] >= threshold]:
        ix, iy = int(round(float(x))), int(round(float(y)))
        left, right = max(0, ix - 6), min(width, ix + 7)
        top, bottom = max(0, iy - 6), min(height, iy + 7)
        ys, xs = np.mgrid[top:bottom, left:right]
        weight = np.exp(-((xs - x)**2 + (ys - y)**2) / 8).astype(np.float32)
        choose = weight * quality / 100 > maps[4, top:bottom, left:right]
        presence = weight * quality / 100 if soft else weight
        values = (presence, presence * math.cos(math.radians(float(theta))),
                  presence * math.sin(math.radians(float(theta))), weight * quality / 100)
        for channel, value in enumerate(values, 1):
            view = maps[channel, top:bottom, left:right]
            view[choose] = value[choose]
    return torch.from_numpy(maps)

def conditioning_input(
    image: NDArray[np.float32], points: Points, threshold: int, conditioning: Conditioning,
) -> Tensor:
    if conditioning == "hard":
        return anchor_input(image, points, threshold)
    if conditioning == "image_only":
        return anchor_input(image, points[:0], 101)
    if conditioning == "soft_quality":
        return anchor_input(image, points, 0, soft=True)
    raise ValueError(f"Unknown minutiae conditioning: {conditioning}")

def trusted_points(points: Points, threshold: int, conditioning: Conditioning) -> Points:
    if conditioning == "hard":
        return points[points[:, 3] >= threshold]
    if conditioning in ("image_only", "soft_quality"):
        return points[:0]
    raise ValueError(f"Unknown minutiae conditioning: {conditioning}")

def supervision(
    confirmed: Points, all_reference: Points, shape: tuple[int, int],
    valid_shape: tuple[int, int] | None = None,
) -> dict[str, Tensor]:
    height, width = shape
    gh, gw = math.ceil(height / STRIDE), math.ceil(width / STRIDE)
    heat = np.zeros((gh, gw), dtype=np.float32)
    valid = np.ones_like(heat)
    if valid_shape is not None:
        ys, xs = np.mgrid[:gh, :gw]
        valid[(ys * STRIDE >= valid_shape[0]) | (xs * STRIDE >= valid_shape[1])] = 0
    positive = np.zeros_like(heat)
    offsets = np.zeros((2, gh, gw), dtype=np.float32)
    directions = np.zeros_like(offsets)
    known = {tuple(point[:3]) for point in confirmed}
    for point in all_reference:
        if tuple(point[:3]) not in known:
            ix, iy = np.floor(point[:2] / STRIDE).astype(int)
            valid[max(0, iy - 3):iy + 4, max(0, ix - 3):ix + 4] = 0
    for x, y, theta, _ in confirmed:
        if not (0 <= x < width and 0 <= y < height):
            continue
        ix, iy = int(x // STRIDE), int(y // STRIDE)
        ys, xs = np.mgrid[max(0, iy - 2):min(gh, iy + 3), max(0, ix - 2):min(gw, ix + 3)]
        patch = np.exp(-((xs - ix)**2 + (ys - iy)**2) / 2).astype(np.float32)
        region = heat[max(0, iy - 2):min(gh, iy + 3), max(0, ix - 2):min(gw, ix + 3)]
        np.maximum(region, patch, out=region)
        positive[iy, ix] = 1
        valid[iy, ix] = 1
        offsets[:, iy, ix] = (x / STRIDE - ix, y / STRIDE - iy)
        directions[:, iy, ix] = (math.cos(math.radians(float(theta))),
                                math.sin(math.radians(float(theta))))
    return {key: torch.from_numpy(value) for key, value in {
        "heat": heat, "valid": valid, "positive": positive,
        "offset": offsets, "direction": directions,
    }.items()}

def missing_points(confirmed: Points, anchors: Points) -> Points:
    if len(anchors) >= 150:
        return confirmed[:0].copy()
    keep = np.ones(len(confirmed), dtype=bool)
    matches = correspondences(anchors, confirmed)
    keep[matches[:, 1]] = False
    if len(anchors) and len(confirmed):
        keep &= np.all(np.linalg.norm(
            confirmed[:, None, :2] - anchors[None, :, :2], axis=2,
        ) >= 8, axis=1)
    return confirmed[keep].copy()

def restoration_supervision(
    confirmed: Points, all_reference: Points, anchors: Points, shape: tuple[int, int],
    valid_shape: tuple[int, int] | None = None,
) -> dict[str, Tensor]:
    missing = missing_points(confirmed, anchors)
    target = supervision(missing, all_reference, shape, valid_shape)
    local = torch.zeros_like(target["valid"])
    # Only local neighborhoods of confirmed missing points supply pseudo-negatives.
    # Unobserved regions and failed consensus must not become background labels.
    for x, y, *_ in missing:
        ix, iy = int(x // STRIDE), int(y // STRIDE)
        local[max(0, iy - 3):iy + 4, max(0, ix - 3):ix + 4] = 1
    target["valid"] *= local
    return target

def ablation_supervision(
    confirmed: Points, all_reference: Points, shape: tuple[int, int],
    variant: SupervisionVariant, valid_shape: tuple[int, int] | None = None,
) -> dict[str, Tensor]:
    if variant == "reference_partial":
        return restoration_supervision(
            all_reference, all_reference, all_reference[:0], shape, valid_shape,
        )
    if variant == "consensus_full":
        return supervision(confirmed, confirmed, shape, valid_shape)
    if variant == "reference_full":
        return supervision(all_reference, all_reference, shape, valid_shape)
    raise ValueError(f"Unknown ablation supervision variant: {variant}")

class ConvBlock(nn.Sequential):
    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__(
            nn.Conv2d(inputs, outputs, 3, padding=1),
            nn.GroupNorm(8, outputs), nn.SiLU(),
            nn.Conv2d(outputs, outputs, 3, padding=1),
            nn.GroupNorm(8, outputs), nn.SiLU(),
        )

class MinutiaeUNet(nn.Module):
    def __init__(self, widths: tuple[int, int, int, int] = (16, 32, 64, 128)) -> None:
        super().__init__()
        if len(widths) != 4 or any(width <= 0 or width % 8 for width in widths):
            raise ValueError("Minutiae widths must be four positive multiples of eight.")
        a, b, c, d = widths
        self.enc1 = ConvBlock(5, a)
        self.enc2 = ConvBlock(a, b)
        self.enc3 = ConvBlock(b, c)
        self.center = ConvBlock(c, d)
        self.decoder = ConvBlock(c + d, c)
        self.head = nn.Conv2d(c, 5, 1)
        nn.init.constant_(self.head.bias[0], -2.19)

    def forward(self, image: Tensor) -> Tensor:
        if image.ndim != 4 or image.shape[1] != 5 or min(image.shape[-2:]) < 16:
            raise ValueError("Expected five-channel NCHW input.")
        height, width = image.shape[-2:]
        image = F.pad(image, (0, (-width) % 8, 0, (-height) % 8))
        a = self.enc1(image)
        b = self.enc2(F.max_pool2d(a, 2))
        c = self.enc3(F.max_pool2d(b, 2))
        center = self.center(F.max_pool2d(c, 2))
        decoded = self.decoder(torch.cat((
            c, F.interpolate(center, size=c.shape[-2:], mode="bilinear", align_corners=False),
        ), dim=1))
        return self.head(decoded)[..., :math.ceil(height / STRIDE), :math.ceil(width / STRIDE)]

def prediction_loss(output: Tensor, target: dict[str, Tensor]) -> Tensor:
    probability = output[:, 0].sigmoid().clamp(1e-6, 1 - 1e-6)
    heat, valid, positive = (target[key] for key in ("heat", "valid", "positive"))
    normalization = positive.sum().clamp_min(1)
    detection = -(
        positive * (1 - probability)**2 * probability.log()
        + (1 - positive) * valid * (1 - heat)**4 * probability**2 * (1 - probability).log()
    ).sum() / normalization
    offsets = ((output[:, 1:3].sigmoid() - target["offset"]).abs()
               * positive[:, None]).sum() / normalization
    directions = F.normalize(output[:, 3:5], dim=1, eps=1e-6)
    angular = ((1 - (directions * target["direction"]).sum(dim=1))
               * positive).sum() / normalization
    return detection + offsets + angular

def decode(
    output: Tensor, shape: tuple[int, int], threshold: float,
    anchors: Points | None = None, anchor_threshold: int = 101,
) -> Points:
    if output.ndim != 3 or output.shape[0] != 5 or not torch.isfinite(output).all():
        raise ValueError("Invalid minutiae network output.")
    if not 0 < threshold <= 1:
        raise ValueError("Invalid prediction confidence threshold.")
    height, width = shape
    probability = output[0].sigmoid()
    peaks = (probability >= threshold) & (probability == F.max_pool2d(
        probability[None, None], 3, 1, 1,
    )[0, 0])
    ys, xs = torch.where(peaks)
    offset = output[1:3, ys, xs].sigmoid()
    theta = torch.atan2(output[4, ys, xs], output[3, ys, xs]) * 180 / math.pi % 360
    candidates = torch.stack((
        (xs + offset[0]) * STRIDE, (ys + offset[1]) * STRIDE,
        theta, probability[ys, xs] * 100,
    ), dim=1).detach().cpu().numpy().astype(np.float32)
    candidates = candidates[(candidates[:, 0] < width) & (candidates[:, 1] < height)]
    trusted = (anchors[anchors[:, 3] >= anchor_threshold] if anchors is not None
               else np.empty((0, 4), dtype=np.float32))
    if threshold == 1:
        return trusted.copy()
    chosen: list[NDArray[np.float32]] = list(trusted)
    # BOZORTH3 defaults to 150 points. Additions must not crowd out anchors.
    if len(chosen) >= 150:
        return trusted.copy()
    for index in np.argsort(-candidates[:, 3], kind="stable"):
        point = candidates[index]
        if not chosen or np.all(np.linalg.norm(
            np.asarray(chosen)[:, :2] - point[:2], axis=1,
        ) >= 8):
            chosen.append(point)
        if len(chosen) == 150:
            break
    return np.asarray(chosen, dtype=np.float32).reshape(-1, 4)
