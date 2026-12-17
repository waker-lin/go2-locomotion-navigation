#!/usr/bin/env python3
"""Recompute the published Go2 navigation and prediction tables, offline.

Run python tools/verify_results.py from the checkout (Python 3.10+, stdlib).
The two splits use independent case grids. Each navigation case is identified
by layout, condition, reset seed and goal slot. One planning call covers the
whole active batch, including guidance. Durations are seconds, distances are
metres and planning times are milliseconds. The first five calls of EACH run
are present in the data and excluded from the reported latency distributions.

Prediction rows provide ten per-step RMSEs, confusion counts and Brier scores.
The check aggregates those scores and never loads a model or simulator.
"""
import csv
import hashlib
import io
import json
import math
import statistics
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path


DATA = Path(__file__).resolve().parents[1] / "data" / "navigation"
# Also detect changes that leave aggregates unchanged, e.g. one warmup time.
CSV_SHA256 = "f6c7fb1d1a0d123b5174fa597fe4c92816ba0a1568a47af8e020643376fcf41b"
METHODS = ("direct_constant_geo", "direct_fdm_geo", "grid_constant_geo",
           "grid_fdm_geo", "grid_fdm_geo_no_risk")
PAIRS = (("direct_fdm_geo", "grid_fdm_geo"),
         ("direct_constant_geo", "grid_constant_geo"),
         ("grid_constant_geo", "grid_fdm_geo"),
         ("grid_fdm_geo_no_risk", "grid_fdm_geo"))
CONDITIONS = ("obstacle", "rough", "push")
GOALS = {
    "unseen": ((4.4, .2), (4.2, -.85), (4.6, 1.15), (4.5, -.35)),
    "recheck": ((4, 0), (4, 1), (4, -1), (4, .5)),
}


def require(ok, context):
    if not ok:
        raise ValueError(context)


def read_tables():
    names = ["prediction.csv", "prediction-seeds.csv", "initial-batches.csv"]
    names.extend(f"{tag}-{suffix}.csv" for tag in GOALS
                 for suffix in ("episodes", "calls", "cells", "methods", "paired", "timeouts"))
    tables = {}
    digest = hashlib.sha256()
    for name in sorted(names):
        data = (DATA / name).read_bytes().replace(b"\r\n", b"\n")
        digest.update(name.encode("ascii") + b"\0" + data)
        reader = csv.DictReader(io.StringIO(data.decode("utf-8")), strict=True)
        fields = reader.fieldnames
        require(fields and len(set(fields)) == len(fields), f"{name}: missing or duplicate column")
        rows = list(reader)
        require(rows and all(None not in r and None not in r.values() for r in rows),
                f"{name}: empty or malformed CSV")
        tables[name[:-4]] = rows
    return tables, digest.hexdigest()


def number(value):
    x = float(value)
    require(math.isfinite(x), "Non-finite number")
    return x


def close(a, b):
    # Episode norms and per-step prediction errors were recorded in float32.
    return math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-7)


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def compare(table, fields, expected, name):
    """Exact row keys and counts, with a small tolerance for derived floats."""
    pending = dict(expected)
    for row in table:
        key = tuple(row[f] for f in fields)
        require(key in pending, f"{name}: unexpected or duplicate {key}")
        values = pending.pop(key)
        require(set(row) == set(fields) | set(values), f"{name}: wrong columns")
        for field, want in values.items():
            actual = row[field]
            if want is None:
                ok = actual == ""
            elif isinstance(want, int):
                ok = actual == str(want)
            else:
                ok = close(number(actual), want)
            require(ok, f"{name} {key}: {field} should be {want}, found {actual}")
    require(not pending, f"{name}: missing {len(pending)} rows")


def design(tag):
    if tag == "unseen":
        scenarios = product(("mirror", "gate", "slalom", "bend"), CONDITIONS, (13601, 13602, 13603))
        return list(scenarios), METHODS
    old = list(product(("wide", "offset", "staggered"), ("obstacle",), (12731, 12732)))
    old.extend(product(("box",), CONDITIONS, (12631, 12632)))
    return old, METHODS + ("direct_fdm_geo_no_risk",)


def run_key(r):
    return r["layout"], r["condition"], int(r["seed"]), r["method"]


def episodes(tag, rows, scenarios, methods):
    runs = {(*scene, method): {} for scene, method in product(scenarios, methods)}
    for r in rows:
        key, slot = run_key(r), int(r["env"])
        require(r["tag"] == tag and key in runs and slot in range(4) and slot not in runs[key],
                f"{tag}: unknown or repeated episode {key}, slot {slot}")
        point = number(r["gx"]), number(r["gy"])
        require(math.dist(point, GOALS[tag][slot]) < 1e-6, f"{key}: mismatched goal in slot {slot}")
        e = {k: int(r[k]) for k in ("reached", "timeout", "contact", "stalled", "resets", "fallback")}
        e.update({k: number(r[k]) for k in ("duration", "path", "remaining", "last5_displacement")})
        require(sorted((e["reached"], e["timeout"], e["contact"])) == [0, 0, 1],
                f"{key}: expected one terminal outcome")
        require(0 < e["duration"] <= 20 and close(round(e["duration"]*50), e["duration"]*50)
                and e["path"] > 0 and min(e["remaining"], e["last5_displacement"], e["resets"], e["fallback"]) >= 0,
                f"{key}: invalid distance, time or counter")
        # The last logged pose can precede auto-reset by 20 ms. The simulation's
        # goal and contact flags determine success, not this diagnostic distance.
        require((not e["timeout"] or e["duration"] >= 19.98)
                and (not e["reached"] or e["remaining"] < .55), f"{key}: inconsistent termination")
        stalled = int(e["timeout"] and e["last5_displacement"] < .2)
        e["eff"] = e["reached"] * min(1., math.hypot(*point) / e["path"])
        require(stalled == e["stalled"] and close(e["eff"], number(r["eff"])), f"{key}: stall or efficiency")
        runs[key][slot] = e
    require(all(len(run) == 4 for run in runs.values()), f"{tag}: incomplete four-goal run")
    return runs


def initial_batches(tag, records, scenes):
    # Before the first command all methods share the same reset. The grid
    # planner's first waypoint events identify the ready slots at step 15.
    # On rough ground some slots lack enough foot-contact history until later.
    starts = {}
    for r in records:
        require(r["tag"] in GOALS, "Unknown split in initial batches")
        if r["tag"] != tag:
            continue
        scene = r["layout"], r["condition"], int(r["seed"])
        mask = [int(r[f"ready_{i}"]) for i in range(4)]
        require(scene not in starts and set(mask) <= {0, 1} and any(mask)
                and (all(mask) or scene[1] == "rough"), f"{tag}: invalid first batch {scene}")
        starts[scene] = [i for i, ready in enumerate(mask) if ready]
    require(set(starts) == set(scenes), f"{tag}: unmatched first batches")
    return starts


def planning(tag, calls, runs, starts):
    """Reconstruct active slots at each planning tick from first termination."""
    seen = defaultdict(dict)
    for row in calls:
        key, i = run_key(row), int(row["call"])
        ms, size = number(row["ms"]), int(row["active"])
        require(key in runs and i > 0 and i not in seen[key] and ms > 0 and 1 <= size <= 4,
                f"{tag}: invalid or duplicate call {key} #{i}")
        seen[key][i] = ms, size
    result = {}
    for key, slots in runs.items():
        last = [round(slots[j]["duration"] * 50) - 1 for j in range(4)]
        # Zero-based physical steps. The first plan follows the history warmup.
        ticks = range(15, max(last), 5)
        require(set(seen[key]) == set(range(1, len(ticks)+1)), f"{key}: missing or extra planning calls")
        timed, full, reordered = [], [], 0
        for i, step in enumerate(ticks, 1):
            ms, size = seen[key][i]
            active = starts[key[:3]] if i == 1 else [j for j in range(4) if step < last[j]]
            require(len(active) == size, f"{key}: wrong active batch at call {i}")
            reordered += int(active != list(range(size)))
            if i > 5:
                timed.append(ms)
                if size == 4:
                    full.append(ms)
        result[key] = timed, full, reordered
    return result


def p95(values):
    return statistics.quantiles(values, n=100, method="inclusive")[94]


def aggregate(keys, runs, timings):
    rows = [e for k in keys for e in runs[k].values()]
    ms = [t for k in keys for t in timings[k][0]]
    four = [t for k in keys for t in timings[k][1]]
    return dict(n=len(rows), reached=sum(e["reached"] for e in rows), contacts=sum(e["contact"] for e in rows),
                timeouts=sum(e["timeout"] for e in rows), stalled=sum(e["stalled"] for e in rows),
                reset_count=sum(e["resets"] for e in rows), fallback_count=sum(e["fallback"] for e in rows),
                efficiency=mean(e["eff"] for e in rows if e["reached"]),
                weighted_efficiency=mean(e["eff"] for e in rows), calls=len(ms),
                p50=statistics.median(ms), p95=p95(ms), over100=mean(t > 100 for t in ms),
                four_calls=len(four), four_p50=statistics.median(four), four_p95=p95(four),
                reordered=sum(timings[k][2] for k in keys))


def timeout_stats(rows):
    failed = [e for e in rows if e["timeout"]]
    return dict(timeouts=len(failed), stalled=sum(e["stalled"] for e in failed),
                under_075=sum(e["remaining"] < .75 for e in failed), under_100=sum(e["remaining"] < 1 for e in failed),
                median_remaining=statistics.median(e["remaining"] for e in failed),
                median_last5_displacement=statistics.median(e["last5_displacement"] for e in failed))


def paired(runs, scenarios, a, b):
    matches = [(runs[s + (a,)][i], runs[s + (b,)][i]) for s, i in product(scenarios, range(4))]
    common = [(x, y) for x, y in matches if x["reached"] and y["reached"]]
    return dict(n=len(matches), both=len(common), gain=sum(x["reached"] < y["reached"] for x, y in matches),
                loss=sum(x["reached"] > y["reached"] for x, y in matches),
                common_path_delta_m=mean(y["path"] - x["path"] for x, y in common),
                common_duration_delta_s=mean(y["duration"] - x["duration"] for x, y in common))


def navigation(tables, tag):
    scenes, methods = design(tag)
    runs = episodes(tag, tables[tag + "-episodes"], scenes, methods)
    starts = initial_batches(tag, tables["initial-batches"], scenes)
    timing = planning(tag, tables[tag + "-calls"], runs, starts)
    cells = defaultdict(list)
    totals, timeouts = {}, {}
    for k in runs:
        layout, condition, _, method = k
        cells[layout, condition, method].append(k)
    for m in methods:
        keys = [k for k in runs if k[-1] == m]
        totals[m,] = aggregate(keys, runs, timing)
        timeouts[m,] = timeout_stats(e for k in keys for e in runs[k].values())
    comparisons = {(a, b): paired(runs, scenes, a, b) for a, b in PAIRS}
    for label, keys, data in (
        ("methods", ["method"], totals), ("timeouts", ["method"], timeouts),
        ("paired", ["a", "b"], comparisons),
        ("cells", ["layout", "condition", "method"], {k: aggregate(v, runs, timing) for k, v in cells.items()}),
    ):
        compare(tables[f"{tag}-{label}"], keys, data, f"{tag}-{label}")

    lines = [f"{tag}: {len(runs)*4} episodes, {len(scenes)*4} matched goals per method",
             "  method                   reached  contact  timeout  stalled  p50/p95 ms"]
    for (name,), v in totals.items():
        lines.append(f"  {name:24s} {v['reached']:7} {v['contacts']:8} {v['timeouts']:8} "
                     f"{v['stalled']:8}  {v['p50']:.2f}/{v['p95']:.2f}")
    p = comparisons["direct_fdm_geo", "grid_fdm_geo"]
    lines.append(f"  Grid vs direct FDM: {p['gain']} gains, {p['loss']} losses, {p['both']} shared successes"
                 f" ({p['common_path_delta_m']:+.2f} m, {p['common_duration_delta_s']:+.2f} s)")
    return lines


def prediction(tables):
    datasets = {"wide": 2027, "rotated": 2013}
    variants = ("full", "no_terrain", "current_only", "no_proprio", "no_future_actions")
    pending = set(product(datasets, variants, range(42, 46))) | {(d, "deployed_nav", None) for d in datasets}
    groups, positives = defaultdict(list), {}
    for r in tables["prediction-seeds"]:
        d, v = r["dataset"], r["variant"]
        key = d, v, int(r["train_seed"]) if r["train_seed"] else None
        require(key in pending and int(r["samples"]) == datasets[d], f"Unexpected prediction row {key}")
        pending.remove(key)
        tp, tn, fp, fn = (int(r[k]) for k in ("tp", "tn", "fp", "fn"))
        require(min(tp, tn, fp, fn) >= 0 and tp + tn + fp + fn == 10 * datasets[d]
                and positives.setdefault(d, tp + fn) == tp + fn, f"{key}: inconsistent labels")
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn)
        require((number(r["failure_precision"]) if r["failure_precision"] else None) == precision
                and close(number(r["failure_recall"]), recall), f"{key}: precision or recall")
        steps = [number(x) for x in json.loads(r["rmse_by_step_m"])]
        require(len(steps) == 10 and min(steps) >= 0, f"{key}: invalid prediction horizon")
        xy = math.sqrt(statistics.fmean(x*x for x in steps))
        brier = number(r["brier"])
        require(close(xy, number(r["xy_rmse_m"])) and 0 <= brier <= 1, f"{key}: prediction error")
        groups[d, v].append((xy, steps[-1], precision, recall, brier))
    require(not pending, f"Missing {len(pending)} prediction rows")
    summary = {}
    for (d, v), values in groups.items():
        xy, last, precision, recall, brier = zip(*values)
        summary[d, v] = dict(samples=datasets[d], seeds=len(values), xy=mean(xy), min_xy=min(xy), max_xy=max(xy),
                             last=mean(last), precision=mean(precision), recall=mean(recall), brier=mean(brier))
    compare(tables["prediction"], ["dataset", "variant"], summary, "prediction")
    lines = ["Prediction: 20 matched ablations and 1 deployed model per dataset"]
    for d in datasets:
        lines.append(f"  {d} XY RMSE (m): " + ", ".join(f"{v}={summary[d,v]['xy']:.4f}"
                                                       for v in (*variants, "deployed_nav")))
    return lines


def main():
    tables, digest = read_tables()
    report = navigation(tables, "unseen") + navigation(tables, "recheck") + prediction(tables)
    require(digest == CSV_SHA256, "CSV snapshot differs from the published inputs")
    print(*report, sep="\n")
    print("PASS: episode grids, paired outcomes, timeouts, planning latency and prediction summaries")


if __name__ == "__main__":
    try:
        main()
    except OSError as exc:
        sys.exit(f"FAIL: cannot read {Path(exc.filename).name if exc.filename else 'CSV'}")
    except (ValueError, KeyError, TypeError, ArithmeticError, csv.Error) as exc:
        sys.exit(f"FAIL: {exc}")
