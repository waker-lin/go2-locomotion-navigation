#!/usr/bin/env python3
"""Recompute the published Go2 control comparisons from aggregate data (stdlib)."""
import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import sys
from itertools import product
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "control"
CSV_SHA256 = "12433e20e1e3a989a52d01f47c1e769cb0850557a475d85aa9157aee4841c886"
VARIANTS = ("sym", "clean", "asym", "contact", "sync", "reward", "combo", "fixed")
SEEDS = (42, 43)
CONDITIONS = ("nominal", "push", "rough")
COMMANDS = {"forward": (.5, 0, 0), "stand": (0, 0, 0), "lateral": (0, .25, 0), "turn": (0, 0, .5)}
AXES = ("vx", "vy", "yaw_rate")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_tables():
    """Verify the frozen CSV snapshot, allowing either LF or CRLF checkouts."""
    tables = {}
    digest = hashlib.sha256()
    for name in ("isaac", "mujoco", "training"):
        path = DATA / (name + ".csv")
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        digest.update(path.name.encode("ascii") + b"\0" + raw)
        tables[name] = list(csv.DictReader(io.StringIO(raw.decode("utf-8")), strict=True))
    require(digest.hexdigest() == CSV_SHA256, "Control tables differ from the published snapshot")
    return tables


def support(row, n):
    counts = [int(row[f"support_{k}"]) for k in range(5)]
    diag, side, end = (int(row[k + "_frames"]) for k in ("diagonal", "lateral", "fore_hind"))
    feet = int(row["contact_samples"])
    require(min(*counts, diag, side, end) >= 0 and sum(counts) == n, "Invalid support histogram")
    require(diag + side + end == counts[2], "Two-foot support classes do not add up")
    require(feet == sum(k * c for k, c in enumerate(counts)) and feet > 0, "Invalid foot count")

    # The diagonal penalty is constant within each of these support classes.
    vx, vy, _ = COMMANDS[row["case"]]
    gate = min(1., max(0., (math.hypot(vx, vy) - .20) / .25))
    cost_sum = .5 * (counts[0] + counts[4]) + .75 * (counts[1] + counts[3]) + side + end
    return dict(diagonal_fraction=diag / n, four_foot_fraction=counts[4] / n,
                diagonal_cost=gate * cost_sum / n, load_cost=float(row["load_cost_sum"]) / n,
                contact_speed_mps=float(row["foot_speed_sum"]) / feet,
                absolute_power_w=float(row["power_sum_w"]) / n,
                torque_rms_nm=math.sqrt(float(row["torque_sq_sum"]) / (12 * n)),
                tilt_rms_deg=math.sqrt(float(row["tilt_deg_sq_sum"]) / n))


def evaluation(rows, isaac):
    models = set(product(VARIANTS, SEEDS))
    if isaac:
        models.add(("parent", 0))
    conditions = CONDITIONS if isaac else ("nominal",)
    expected = {(v, s, c, task) for v, s in models for c in conditions for task in COMMANDS}
    results = {}
    windows = frames = total_failures = 0
    for row in rows:
        task = row["case"]
        key = row["variant"], int(row["seed"]), row.get("condition", "nominal"), task
        require(key in expected, f"Duplicate or unexpected trial {key}")
        expected.remove(key)
        count, failures, n = (int(row[k]) for k in ("windows", "failures", "frames"))
        require((count, failures, n) == ((8, 0, 4000) if isaac else (4, 0, 3600)),
                f"Unexpected window or frame count {key}")
        windows += count
        frames += n
        total_failures += failures
        metrics = support(row, n) if isaac else {}
        for axis, command in zip(AXES, COMMANDS[task]):
            if isaac:
                mean = float(row[axis + "_sum"]) / n
                rmse = math.sqrt(float(row[axis + "_sse"]) / n)
            else:
                # The second simulator only exported per-run aggregates.
                mean = float(row[axis + "_mean"])
                rmse = float(row[axis + "_rmse"])
            require(rmse + 1e-10 >= abs(mean - command), f"RMSE below absolute bias {key} {axis}")
            metrics[axis + "_mean"] = mean
            metrics[axis + "_rmse"] = rmse
        require(all(map(math.isfinite, metrics.values())), f"Non-finite result {key}")
        results[key] = metrics
    require(not expected, f"Missing {len(expected)} trials")
    return results, dict(windows=windows, frames=frames, failures=total_failures)


def training(rows):
    expected = set(product(VARIANTS, SEEDS))
    updates = optimizer_steps = 0
    runs = {}
    for row in rows:
        key = row["variant"], int(row["seed"])
        require(key in expected, f"Duplicate or unexpected training run {key}")
        expected.remove(key)
        n, steps, k = (int(row[x]) for x in ("updates", "optimizer_steps", "last_k"))
        require((n, steps, k) == (200, 4000, 50), f"Unequal training budget {key}")
        updates += n
        optimizer_steps += steps
        values = {x: float(row[x]) for x in ("kl", "clip_fraction", "gradient_clip_fraction",
                                            "value_loss", "explained_variance", "lr")}
        require(all(map(math.isfinite, values.values())) and values["lr"] > 0 and values["kl"] >= 0
                and 0 <= values["clip_fraction"] <= 1 and 0 <= values["gradient_clip_fraction"] <= 1,
                f"Invalid optimizer statistics {key}")
        if key[0] == "fixed":
            require(math.isclose(values["lr"], 5e-5), f"Unexpected fixed learning rate {key}")
        runs[key] = values
    require(not expected, "Missing training runs")
    return runs, dict(runs=len(runs), updates=updates, optimizer_steps=optimizer_steps)


def seed_mean(rows):
    return {k: statistics.fmean(r[k] for r in rows) for k in rows[0]}


def verify():
    tables = load_tables()
    isaac, counts = evaluation(tables["isaac"], True)
    mujoco, transfer = evaluation(tables["mujoco"], False)
    logs, budget = training(tables["training"])
    by_variant = {}
    for v in ("parent", *VARIANTS):
        seeds = (0,) if v == "parent" else SEEDS
        summary = {cond: {case: seed_mean([isaac[v, s, cond, case] for s in seeds])
                          for case in COMMANDS} for cond in CONDITIONS}
        if v != "parent":
            summary["mujoco"] = {case: seed_mean([mujoco[v, s, "nominal", case] for s in seeds])
                                 for case in COMMANDS}
            summary["last50"] = seed_mean([logs[v, s] for s in seeds])
        by_variant[v] = summary

    paired = []
    for seed in SEEDS:
        def value(variant, case, metric, dataset=isaac):
            return dataset[variant, seed, "nominal", case][metric]

        def delta(variant, case, metric, dataset=isaac):
            return value(variant, case, metric, dataset) - value("asym", case, metric, dataset)

        paired.append(dict(seed=seed,
            reward_diagonal_pp=100 * delta("reward", "forward", "diagonal_fraction"),
            reward_power_w=delta("reward", "forward", "absolute_power_w"),
            reward_contact_speed_mps=delta("reward", "forward", "contact_speed_mps"),
            reward_lateral_rmse=delta("reward", "lateral", "vy_rmse"),
            contact_lateral_rmse=delta("contact", "lateral", "vy_rmse"),
            contact_forward_rmse=delta("contact", "forward", "vx_rmse"),
            contact_mujoco_lateral_rmse=delta("contact", "lateral", "vy_rmse", mujoco)))
    return dict(training=budget, isaac=counts, mujoco=transfer,
                variant_means=by_variant, paired_deltas_vs_asym=paired)


def display(report):
    b = report["training"]
    print(f"{b['runs']} training runs | {b['updates']} PPO updates | {b['optimizer_steps']} optimizer steps")
    print(f"{report['isaac']['windows']} Isaac Sim windows | {report['mujoco']['windows']} MuJoCo episodes")
    print("Flat ground: seed means. RMSE and speed in m/s, power in W.")
    print("variant   forward  lateral  diagonal   foot speed    power   MJ lateral")
    variants = report["variant_means"]
    for name, values in variants.items():
        f = values["nominal"]["forward"]
        lateral = values["nominal"]["lateral"]["vy_rmse"]
        mj = f'{values["mujoco"]["lateral"]["vy_rmse"]:.4f}' if "mujoco" in values else "n/a"
        print(f"{name:8}  {f['vx_rmse']:7.4f}  {lateral:7.4f}  {f['diagonal_fraction']:8.2%}"
              f"   {f['contact_speed_mps']:10.4f}  {f['absolute_power_w']:7.2f}   {mj:>10}")
    print("Paired differences on flat ground (variant minus asym):")
    for p in report["paired_deltas_vs_asym"]:
        print(f"  Seed {p['seed']} | reward: diagonal {p['reward_diagonal_pp']:+.2f} pp,"
              f" power {p['reward_power_w']:+.2f} W, contact speed {p['reward_contact_speed_mps']:+.4f} m/s"
              f" | contact: lateral RMSE {p['contact_lateral_rmse']:+.4f} m/s")
    baseline = variants["asym"]["nominal"]["lateral"]["vy_rmse"]
    contact = variants["contact"]["nominal"]["lateral"]["vy_rmse"]
    print(f"Contact critic: lateral RMSE reduction vs asym = {1 - contact / baseline:.2%}.")
    reward = variants["reward"]["nominal"]["lateral"]["vy_rmse"]
    print(f"Reward shaping: lateral RMSE rose from {baseline:.4f} to {reward:.4f} m/s.")
    print("PASS: aggregate arithmetic, matched cases and published CSV snapshot")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Include all conditions and optimizer metrics")
    args = parser.parse_args()
    try:
        result = verify()
        if args.json:
            print(json.dumps(result, indent=2, allow_nan=False))
        else:
            display(result)
    except (OSError, ValueError, ArithmeticError, csv.Error, KeyError) as error:
        sys.exit(f"FAIL: {error}")
