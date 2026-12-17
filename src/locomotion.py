"""NumPy port of the Go2 gait shaping and matched-width critic ablations.

All arrays are batched. Foot columns follow FL, FR, RL, RR. The two costs
use 3-D net contact force magnitude (N) and world-frame XY foot speed (m/s).
"""

from dataclasses import dataclass

import numpy as np


FOOT_NAMES = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")


@dataclass(frozen=True)
class Variant:
    critic: str = "asym"
    diagonal_weight: float = 0.0
    load_weight: float = 0.0
    adaptive_lr: bool = True


# Metadata only for the learning-rate schedule. PPO itself lives upstream.
VARIANTS = {
    "sym": Variant(critic="sym"),
    "clean": Variant(critic="clean"),
    "asym": Variant(),
    "contact": Variant(critic="contact"),
    "sync": Variant(diagonal_weight=-0.12),
    "reward": Variant(diagonal_weight=-0.12, load_weight=-0.60),
    "combo": Variant(critic="contact", diagonal_weight=-0.12, load_weight=-0.60),
    "fixed": Variant(adaptive_lr=False),
}


def _rows(values, columns, name, batch=None):
    data = np.asarray(values, dtype=float)
    if data.ndim != 2 or data.shape[1] != columns:
        raise ValueError(f"{name} must have shape (batch, {columns})")
    if batch is not None and len(data) != batch:
        raise ValueError(f"{name} batch size differs")
    if not np.isfinite(data).all():
        raise ValueError(f"non-finite {name}")
    return data


def _feet(values, name, batch=None):
    data = _rows(values, 4, name, batch)
    if np.any(data < 0):
        raise ValueError(f"{name} must contain magnitudes")
    return data


def foot_inputs(forces_w, velocities_w, force_names=FOOT_NAMES, velocity_names=FOOT_NAMES):
    """Resolve sensor and body orders independently before taking magnitudes."""
    def ordered(values, names):
        names = list(names)
        data = np.asarray(values, dtype=float)
        if data.ndim != 3 or data.shape[1:] != (len(names), 3):
            raise ValueError("expected (batch, number of names, 3)")
        if any(names.count(foot) != 1 for foot in FOOT_NAMES):
            raise ValueError("each foot name must occur exactly once")
        return data[:, [names.index(foot) for foot in FOOT_NAMES]]

    force = np.linalg.norm(ordered(forces_w, force_names), axis=-1)
    speed = np.linalg.norm(ordered(velocities_w, velocity_names)[..., :2], axis=-1)
    return _feet(force, "force"), _feet(speed, "speed", len(force))


def diagonal_cost(force, command):
    """Instantaneous support mismatch, gated by commanded translation only."""
    force = _feet(force, "force")
    command = _rows(command, 3, "command", len(force))
    contact = (force > 1.0).astype(float)
    mismatch = 0.5 * (
        np.abs(contact[:, 0] - contact[:, 3]) + np.abs(contact[:, 1] - contact[:, 2])
    )
    support = 0.25 * np.abs(contact.sum(axis=1) - 2)
    speed = np.linalg.norm(command[:, :2], axis=1)
    gate = np.clip((speed - 0.20) / 0.25, 0.0, 1.0)
    return gate * (mismatch + support)


def load_cost(force, speed):
    """Load-weighted squared XY speed, a proxy for stance-foot slip."""
    force = _feet(force, "force")
    speed = _feet(speed, "speed", len(force))
    load = np.where(force > 1.0, np.minimum(force, 120.0), 0.0)
    numerator = (load * np.minimum(speed, 2.0) ** 2).sum(axis=1)
    return numerator / np.maximum(load.sum(axis=1), 40.0)


def reward_delta(force, speed, command, variant, dt=0.02):
    """Additional integrated reward per control step, excluding inherited terms."""
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    cfg = VARIANTS[variant]
    return dt * (
        cfg.diagonal_weight * diagonal_cost(force, command)
        + cfg.load_weight * load_cost(force, speed)
    )


def critic_input(actor, raw, force, speed, variant):
    """Route a 45-D Actor and original 60-D Critic into 68 fixed slots.

    'raw' already includes the original observation scales. Body-frame linear
    velocity and joint effort occupy two separate slices in that tensor.
    This function only constructs the training critic input.
    """
    mode = VARIANTS[variant].critic
    actor = _rows(actor, 45, "actor")
    raw = _rows(raw, 60, "raw critic", len(actor))
    force = _feet(force, "force", len(actor))
    speed = _feet(speed, "speed", len(actor))
    if not np.array_equal(actor[:, 6:9], raw[:, 9:12]):
        raise ValueError("Actor and Critic commands must match")

    result = np.zeros((len(actor), 68))
    if mode == "sym":
        result[:, :45] = actor
    else:
        result[:, :33] = raw[:, 3:36]
        result[:, 33:45] = raw[:, 48:60]
    if mode in ("asym", "contact"):
        result[:, 45:48] = raw[:, :3]
        result[:, 48:60] = raw[:, 36:48]
    if mode == "contact":
        result[:, 60:64] = np.minimum(force / 80.0, 3.0)
        result[:, 64:68] = np.minimum(speed, 3.0)
    return result
