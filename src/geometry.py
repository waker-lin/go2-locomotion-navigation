"""Shared visible-obstacle cost for constant-velocity and learned rollouts."""

import numpy as np

from .active_batch import active_ids


def obstacle_xy(hits, ground_z):
    """Keep finite world XYZ ray returns strictly above the height threshold."""
    hits = np.asarray(hits, dtype=float)
    if hits.shape == (0,):
        hits = hits.reshape(0, 3)
    if hits.ndim != 2 or hits.shape[1] != 3 or not np.isfinite(ground_z):
        raise ValueError("expected (rays, 3) hits and a finite ground height")
    return hits[np.isfinite(hits).all(axis=1) & (hits[:, 2] > ground_z + 0.20), :2]


def _nearest_distance(points, obstacles):
    # Bound working memory even when the ray grid is dense.
    distances = np.full(len(points), np.inf)
    for begin in range(0, len(points), 512):
        block = points[begin:begin + 512]
        best = distances[begin:begin + len(block)]
        for offset in range(0, len(obstacles), 256):
            delta = block[:, None, :] - obstacles[None, offset:offset + 256, :]
            squared = np.einsum("ijk,ijk->ij", delta, delta)
            np.minimum(best, squared.min(axis=1), out=best)
    return np.sqrt(distances)


def geometry_cost(states, start, hits, ground_z, active, margin=0.22):
    """Return the candidate penalty [active, candidates, 1] before time reduction.

    Predicted states have local rows [active, candidates, steps, features].
    Scene arrays (start, hits, ground_z) retain global environment rows.
    The first two state features are world X,Y in metres.
    """
    states = np.asarray(states, dtype=float)
    start = np.asarray(start, dtype=float)
    ground_z = np.asarray(ground_z, dtype=float)
    ids = active_ids(active, len(start))
    if start.ndim != 2 or start.shape[1] < 2 or ground_z.shape != (len(start),):
        raise ValueError("expected full-scene start positions and ground heights")
    if len(hits) != len(start) or states.ndim != 4 or len(states) != len(ids):
        raise ValueError("inconsistent local and global batches")
    if min(states.shape[1:3]) == 0 or states.shape[-1] < 2:
        raise ValueError("expected non-empty XY candidate trajectories")
    if not np.isfinite(states[..., :2]).all() or not np.isfinite(start[ids, :2]).all():
        raise ValueError("positions must be finite")
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("margin must be finite and nonnegative")

    radius = 0.40 + margin
    fraction = np.linspace(0.2, 1.0, 5)[None, None, :, None]
    penalty = np.zeros((*states.shape[:2], 1))
    for local, global_id in enumerate(ids):
        points = obstacle_xy(hits[global_id], ground_z[global_id])
        if not len(points):
            continue
        path = states[local, :, :, :2]
        previous = np.empty_like(path)
        previous[:, 0] = start[global_id, :2]
        previous[:, 1:] = path[:, :-1]
        dense = previous[:, :, None] + fraction * (path - previous)[:, :, None]
        distance = _nearest_distance(dense.reshape(-1, 2), points)
        nearest = distance.reshape(len(path), -1).min(axis=1)
        penalty[local, :, 0] = (
            1000.0 * (nearest < radius) + 50.0 * np.maximum(radius + 0.30 - nearest, 0)
        )
    return penalty
