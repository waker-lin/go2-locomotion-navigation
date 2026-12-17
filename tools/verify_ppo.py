#!/usr/bin/env python3
"""Recompute one Go2 PPO objective from 6,144 recorded transitions using NumPy."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parents[1] / "data" / "control" / "ppo_replay.npz"
SHA256 = "c18119a7db1982ed542bef3204f9beb6b607b31905af9cb875454b20d59015c5"
STEPS, ENVS, ACTIONS = 24, 256, 12
GAMMA, LAMBDA, EPSILON = .99, .95, .2
# Torch reference after the additional update, evaluated on the entire batch.
TORCH_LOSS = -0.033541880548000336
OUTSIDE, ACTIVE = 1311, 909


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_replay():
    require(hashlib.sha256(DATA.read_bytes()).hexdigest() == SHA256, "Unexpected PPO replay digest")
    shapes = {key: (STEPS, ENVS) for key in (
        "raw_reward", "timeout", "done", "reward", "old_value", "returns", "advantages",
        "old_logp", "new_logp")}
    shapes.update({key: (STEPS, ENVS, ACTIONS) for key in ("act", "old_mu", "new_mu")})
    shapes.update(last=(ENVS,), old_sigma=(ACTIONS,), new_sigma=(ACTIONS,))
    replay = {}
    with np.load(DATA, allow_pickle=False) as source:
        require(sorted(source.files) == sorted(shapes), "Unexpected PPO replay fields")
        for key, shape in shapes.items():
            x = source[key]
            require(x.shape == shape and x.dtype.kind in "fub" and np.isfinite(x).all(),
                    f"Invalid tensor {key}")
            replay[key] = x.astype(np.float64)
    for key in ("done", "timeout"):
        require(np.isin(replay[key], (0, 1)).all(), f"Invalid mask {key}")
    return replay


def generalized_advantage(rewards, values, last, done):
    """Expand GAE as a finite series. The product of live masks stops at resets."""
    live = 1 - done
    next_values = np.vstack((values[1:], last[None, :]))
    delta = rewards + GAMMA * live * next_values - values
    estimate = np.zeros_like(delta)
    for start in range(len(delta)):
        weight = np.ones_like(last)
        for step in range(start, len(delta)):
            estimate[start] += weight * delta[step]
            weight *= GAMMA * LAMBDA * live[step]
    return estimate


def log_probability(action, mu, sigma):
    """Independent Gaussian policy, summed across the twelve joint actions."""
    require(np.all(sigma > 0), "Gaussian scale must be positive")
    z = (action - mu) / sigma
    return (-.5 * z**2 - np.log(sigma) - .5 * np.log(2 * np.pi)).sum(axis=-1)


def verify():
    d = load_replay()
    # The original audit deliberately advanced eight environment clocks.
    timeouts = np.zeros((STEPS, ENVS), dtype=bool)
    timeouts[2, :8] = True
    require(np.array_equal(d["timeout"], timeouts) and np.array_equal(d["done"], timeouts),
            "Unexpected timeout or termination mask")

    # This run used RSL-RL's current-state timeout correction. GAE must still
    # stop at every done boundary to avoid borrowing from the reset episode.
    values = d["old_value"]
    rewards = d["raw_reward"] + GAMMA * values * d["timeout"]
    advantages = generalized_advantage(rewards, values, d["last"], d["done"])
    returns = values + advantages
    normalized = (advantages - advantages.mean()) / (advantages.std(ddof=1) + 1e-8)

    old = log_probability(d["act"], d["old_mu"], d["old_sigma"])
    new = log_probability(d["act"], d["new_mu"], d["new_sigma"])
    ratio = np.exp(new - old)
    raw = ratio * normalized
    bounded = np.clip(ratio, 1 - EPSILON, 1 + EPSILON) * normalized
    outside = np.abs(ratio - 1) > EPSILON
    active = bounded < raw
    loss = float(-np.minimum(raw, bounded).mean())

    def max_error(actual, saved):
        return float(np.abs(actual - d[saved]).max())

    errors = dict(reward=max_error(rewards, "reward"), returns=max_error(returns, "returns"),
                  normalized_advantage=max_error(normalized, "advantages"),
                  old_logp=max_error(old, "old_logp"), new_logp=max_error(new, "new_logp"),
                  surrogate=abs(loss - TORCH_LOSS))
    require(all(x < 1e-4 for x in errors.values()) and errors["surrogate"] < 1e-7,
            f"Reference error too large: {errors}")
    require(not (active & ~outside).any(), "Clipping changed an in-range ratio")
    require((int(outside.sum()), int(active.sum())) == (OUTSIDE, ACTIVE), "Clip counts differ")
    return dict(samples=int(ratio.size), timeouts=int(timeouts.sum()), outside=int(outside.sum()),
                active_clip=int(active.sum()), surrogate=loss, torch_surrogate=TORCH_LOSS,
                max_abs_errors=errors)


def display(result):
    n = result["samples"]
    print(f"{STEPS} steps x {ENVS} environments = {n} transitions | {result['timeouts']} timeouts")
    print(f"Ratio outside [0.8, 1.2]: {result['outside']}/{n} ({result['outside']/n:.2%})")
    print(f"Clipping changed objective: {result['active_clip']}/{n} ({result['active_clip']/n:.2%})")
    print(f"Post-update full-batch surrogate loss: {result['surrogate']:.10f}")
    print("Maximum absolute errors vs recorded float32 values:")
    for key, err in result["max_abs_errors"].items():
        print(f"  {key:22} {err:.3e}")
    print("PASS: timeout correction, returns, normalized GAE, Gaussian log probabilities and clipping")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit machine-readable results")
    args = parser.parse_args()
    try:
        result = verify()
        if args.json:
            print(json.dumps(result, indent=2, allow_nan=False))
        else:
            display(result)
    except (OSError, ValueError, ArithmeticError, KeyError) as error:
        sys.exit(f"FAIL: {error}")
