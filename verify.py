"""Check the published design and internal consistency without ML dependencies.

Run with python verify.py [results]. This checks recorded evidence. Only a
retrain can check whether the optimizer and data produced those records.
"""
import csv
import json
import math
from pathlib import Path
import re
from statistics import mean
import sys

TUNE, TEST = (11, 22), range(101, 111)
GRID = {m: (0.005, 0.015, 0.045) for m in ("muon", "fixed", "live")}
GRID["adamw"] = (0.001, 0.003, 0.009)
LAYERS = [f"b{i}_{p}" for i in range(2) for p in ("qkv", "out", "up", "down")]
OBS = [(t, l) for t in range(0, 500, 25) for l in LAYERS]


def check(ok, where):
    if not ok:
        raise ValueError(f"verification failed: {where}")


def table(path, key, expected):
    records = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            k = key(row)
            check(k not in records and None not in row, (path, reader.line_num, k))
            records[k] = row
    mismatch = set(records) ^ set(expected)
    check(not mismatch, (path, "unexpected or missing keys", list(mismatch)[:3]))
    return records


def runkey(r):
    return r["method"], int(r["seed"]), float(r["lr"])


def read_stage(path, stage, seeds, grid):
    expected = [(m, s, lr) for m in grid for s in seeds for lr in grid[m]]
    runs = table(path / f"{stage}.csv", runkey, expected)
    curves = table(path / f"{stage}_curve.csv", lambda r: (*runkey(r), int(r["step"])),
                   [(*k, t) for k in runs for t in range(50, 501, 50)])
    for k, r in curves.items():
        ce = float(r["train_ce"])
        check(r["stage"] == stage and math.isfinite(ce) and ce > 0, ("curve", k))
    return runs


def health(file):
    raw = table(file, lambda r: (int(r["step"]), r["layer"]), OBS)
    gates = {}
    for k, row in raw.items():
        sr, svd, gate = map(float, (row["stable_rank"], row["svd_check"], row["gate"]))
        check(1 <= sr <= 64 and math.isclose(sr, svd, rel_tol=2e-5), (file, k, "rank"))
        check(row["status"] == "success" and 1 < float(row["alpha"]) < math.inf
              and 0 <= float(row["D"]) <= 1 and 1 <= int(row["tail"]) <= 64,
              (file, k, "power-law diagnostics"))
        initial = float(raw[0, k[1]]["stable_rank"])
        want = 0.25 + 0.75 * min(sr / initial, 1)
        check(math.isclose(gate, want, rel_tol=1e-12), (file, k, "gate"))
        gates[k] = gate
    return gates


def verify(path):
    tune = read_stage(path, "tune", TUNE, GRID)
    best = {}
    for m, rates in GRID.items():
        scores = [mean(float(tune[m, s, lr]["ce"]) for s in TUNE) for lr in rates]
        best[m] = rates[scores.index(min(scores))]
    best["replay"] = best["live"]
    for m in ("muon", "fixed"):
        if best[m] != best["live"]:
            best[m + "_matched"] = best["live"]
    frozen = json.loads((path / "frozen.json").read_text())
    check(frozen["rates"] == best, "validation LR selection")
    test = read_stage(path, "test", TEST, {m: [lr] for m, lr in best.items()})

    files = {(s, lr): path / "health" / f"{stage}-{s}-{lr}.csv"
             for stage, runs in (("tune", tune), ("test", test)) for m, s, lr in runs if m == "live"}
    check(set(files.values()) == set((path / "health").glob("*.csv")), "trace inventory")
    gates = {k: health(file) for k, file in files.items()}
    replay = {}
    for t, layer in OBS:
        vals = [gates[s, best["live"]][t, layer] for s in TUNE]
        replay.setdefault(str(t), {})[layer] = mean(vals)
    check(replay == frozen["replay"], "replay must average only the selected tuning runs")

    inputs, finals = {}, set()
    for stage, runs in (("tune", tune), ("test", test)):
        for k, row in runs.items():
            m, s, lr = k
            ce, acc, wall, ww, err = (float(row[f]) for f in
                                      ("ce", "accuracy", "train_s", "ww_s", "max_norm_error"))
            check(row["stage"] == stage and 0 < ce < math.inf and 0 <= acc <= 1, (k, "metrics"))
            check(0 <= ww < wall < math.inf and (ww > 0) == (m == "live"), (k, "timing"))
            pair = row["init_sha256"], row["starts_sha256"]
            final = row["final_sha256"]
            check(all(re.fullmatch("[a-f0-9]{64}", h) for h in (*pair, final)), (k, "digest"))
            check(inputs.setdefault(s, pair) == pair, (k, "unpaired inputs"))
            check(final != pair[0] and final not in finals, (k, "final weights"))
            finals.add(final)
            calls = 0 if m == "adamw" else 4000
            changed = calls if m.startswith("fixed") else 0
            if m in ("live", "replay"):
                g = gates[s, lr].values() if m == "live" else (replay[str(t)][l] for t, l in OBS)
                changed = 25 * sum(v < 1 for v in g)
                check(changed > 0, (k, "inactive allocation"))
            check((int(row["calls"]), int(row["changed"])) == (calls, changed), (k, "updates"))
            check(0 <= err <= (2e-5 if changed else 0), (k, "norm error"))
    check(all(len(set(x)) == len(inputs) for x in zip(*inputs.values())), "reused seed inputs")
    print(f"PASS: {len(tune)} tuning runs, {len(test)} test runs, {len(gates)*len(OBS)} readings")


if __name__ == "__main__":
    verify(Path(sys.argv[1] if len(sys.argv) > 1 else "results"))
