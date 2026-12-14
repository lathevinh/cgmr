"""Paper numerical core, extracted without changing the retained definitions."""

import numpy as np

FAR_TARGETS = np.array([0.001, 0.002, 0.004, 0.01], dtype=np.float64)

def macro_det(
    populations: list[dict[str, np.ndarray]], locked_threshold: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = np.concatenate([p["scores"][p["matchable"]] for p in populations])
    if not np.isfinite(valid).all() or np.any(valid < 0) or np.any(valid != np.floor(valid)):
        raise ValueError("DET requires finite nonnegative integer matchable scores.")
    maximum = int(valid.max()) if len(valid) else 0
    grid = np.unique(np.r_[0, valid, locked_threshold, maximum+1]).astype(np.int64)[::-1]
    fars, frrs = [], []
    for population in populations:
        labels, scores, matchable = (population[k] for k in ("labels", "scores", "matchable"))
        weights = population.get("weights", np.ones(len(labels)))
        genuine, impostor = labels == 1, labels == 0
        gd, id_ = weights[genuine].sum(), weights[impostor].sum()
        if gd <= 0 or id_ <= 0:
            raise ValueError("DET population denominator is zero.")
        accepted = []
        for label in (0, 1):
            mask = matchable & (labels == label)
            histogram = np.bincount(scores[mask].astype(np.int64), weights=weights[mask], minlength=maximum+1)
            suffix = np.r_[np.cumsum(histogram[::-1])[::-1], 0]
            accepted.append(suffix[np.minimum(grid, maximum+1)])
        fars.append(accepted[0]/id_)
        frrs.append(1-accepted[1]/gd)
    far, frr = np.mean(fars, axis=0), np.mean(frrs, axis=0)
    if np.any(np.diff(far) < 0):
        raise ValueError("DET FAR must be monotone ascending.")
    return far, frr, grid

def interpolate_frr(far: np.ndarray, frr: np.ndarray, targets: np.ndarray) -> np.ndarray:
    if len(far) == 0 or np.any(np.diff(far) < 0):
        raise ValueError("Invalid FAR grid.")
    if np.any(targets < far[0]) or np.any(targets > far[-1]):
        raise ValueError("FAR target outside attainable range.")
    keep = np.r_[far[1:] > far[:-1], True]
    return np.interp(targets, far[keep], frr[keep])

def pair_weights(
    multiplicities: np.ndarray, labels: np.ndarray,
    probe_index: np.ndarray, gallery_index: np.ndarray,
) -> np.ndarray:
    wp, wg = multiplicities[probe_index], multiplicities[gallery_index]
    return np.where(labels == 1, wp, wp*wg).astype(np.float64)
