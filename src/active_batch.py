"""Keep the planner's global IDs aligned with compact model observation rows."""

import numpy as np


MODEL_FIELDS = ("states", "proprio_obs", "extero_obs", "add_extero_obs")


def active_ids(active, n_envs):
    """Return an ordered index list. Reject negative IDs and duplicate commands."""
    ids = np.asarray(active)
    if ids.ndim != 1 or ids.size == 0 or ids.dtype.kind not in "iu":
        raise ValueError("expected a non-empty vector of integer environment IDs")
    if np.any(ids < 0) or np.any(ids >= n_envs):
        raise IndexError("environment ID outside the scene")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("duplicate active environment ID")
    return ids.tolist()


def pack_fdm(obs, active):
    """Gather only model inputs from a full scene before one planner call.

    Pass the original global IDs to the planner too. 'start', 'goal' and
    'resample_population' stay in global order. Do not pack an already
    compact batch a second time. The returned mapping shares global fields.
    """
    n_envs = len(obs["start"])
    ids = active_ids(active, n_envs)
    packed = dict(obs)
    for key in MODEL_FIELDS:
        if key in obs:
            if len(obs[key]) != n_envs:
                raise ValueError(f"{key} must contain the entire scene")
            packed[key] = obs[key][ids]
    return packed
