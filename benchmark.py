"""Tune by validation loss, freeze decisions, then evaluate on fresh paired seeds."""
import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
import statistics as stats
import time

import torch
from torch.nn import functional as F

from model import BATCH, CONTEXT, LM, batch, corpus, evaluate
from optimizer import MatrixSteps
from diagnostics import measure

STEPS, PERIOD, WARMUP = 500, 25, 50
TUNE = [11, 22]
TEST = list(range(101, 111))
MATRIX_GRID = [0.005, 0.015, 0.045]
GRIDS = {"adamw": [0.001, 0.003, 0.009], "muon": MATRIX_GRID,
         "fixed": MATRIX_GRID, "live": MATRIX_GRID}
AUX_LR = 0.003
DATA = None


def schedule(t):
    if t < WARMUP:
        return (t + 1) / WARMUP
    return 0.55 + 0.45 * math.cos(math.pi * (t - WARMUP) / (STEPS - WARMUP - 1))


def digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def single(job):
    global DATA
    stage, method, seed, lr, replay = job
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if DATA is None:
        DATA = corpus()
    vocab, train, val, test = DATA
    torch.manual_seed(seed)
    model = LM(vocab)
    layers = model.hidden()
    hidden_ids = {id(p) for p in layers.parameters()}
    params = [p for p in model.parameters() if method == "adamw" or id(p) not in hidden_ids]
    aux = lr if method == "adamw" else AUX_LR
    adam = torch.optim.AdamW(params, lr=aux, betas=(0.9, 0.95), weight_decay=0.01,
                             eps=1e-8, foreach=False)
    matrix = MatrixSteps(layers)
    starts = torch.randint(len(train) - CONTEXT, (STEPS, BATCH),
                           generator=torch.Generator().manual_seed(100000 + seed))
    meta = dict(stage=stage, method=method, seed=seed, lr=lr)
    initial_hash, starts_hash = digest(model.parameters()), digest([starts])
    gates = dict.fromkeys(layers, 0.5 if method.startswith("fixed") else 1.0)
    initial, readings, curve, losses = {}, [], [], []
    diagnostic_s = 0.0
    start = time.perf_counter()
    for t in range(STEPS):
        if t % PERIOD == 0 and method == "live":
            tic = time.perf_counter()
            gates, samples = measure(layers, initial, t)
            diagnostic_s += time.perf_counter() - tic
            readings.extend(samples)
        if t % PERIOD == 0 and method == "replay":
            gates = replay[str(t)]
        x, y = batch(train, starts[t])
        model.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        losses.append(loss.item())
        loss.backward()
        scale = schedule(t)
        adam.param_groups[0]["lr"] = aux * scale
        adam.step()
        if method != "adamw":
            matrix.step(lr * scale, gates)
        if (t + 1) % 50 == 0:
            avg = stats.mean(losses[-50:])
            if not math.isfinite(avg):
                raise FloatingPointError(meta)
            curve.append(dict(**meta, step=t + 1, train_ce=avg))
    seconds = time.perf_counter() - start
    model.eval()
    ce, accuracy = evaluate(model, val if stage == "tune" else test)
    if not math.isfinite(ce) or matrix.max_norm_error > 2e-5:
        raise FloatingPointError(meta)
    result = dict(**meta, ce=ce, accuracy=accuracy, train_s=round(seconds, 6),
                  ww_s=round(diagnostic_s, 6), changed=matrix.changed, calls=matrix.calls,
                  max_norm_error=matrix.max_norm_error, init_sha256=initial_hash,
                  starts_sha256=starts_hash, final_sha256=digest(model.parameters()))
    return result, readings, curve


def collect(pool, jobs, path, stage):
    random.Random(710).shuffle(jobs)
    runs, records, curves = [], {}, []
    for result, readings, curve in pool.imap_unordered(single, jobs, chunksize=1):
        runs.append(result)
        curves.extend(curve)
        m, s, lr = result["method"], result["seed"], result["lr"]
        if readings:
            records[s, lr] = readings
            write_csv(path / "health" / f"{stage}-{s}-{lr}.csv", readings)
        print(stage, len(runs), "/", len(jobs), m, s, lr, result["ce"], result["train_s"], flush=True)
    runs.sort(key=lambda r: (r["method"], r["lr"], r["seed"]))
    curves.sort(key=lambda r: (r["method"], r["lr"], r["seed"], r["step"]))
    write_csv(path / f"{stage}.csv", runs)
    write_csv(path / f"{stage}_curve.csv", curves)
    return runs, records


def freeze(tuned, records):
    chosen = {}
    for name, grid in GRIDS.items():
        def score(lr):
            return stats.mean(r["ce"] for r in tuned if r["method"] == name and r["lr"] == lr)
        chosen[name] = min(grid, key=score)
    chosen["replay"] = chosen["live"]
    for baseline in ("muon", "fixed"):
        if chosen[baseline] != chosen["live"]:
            chosen[baseline + "_matched"] = chosen["live"]
    replay = {}
    for rows in zip(*(records[seed, chosen["live"]] for seed in TUNE), strict=True):
        step, layer = str(rows[0]["step"]), rows[0]["layer"]
        assert all(str(r["step"]) == step and r["layer"] == layer for r in rows)
        replay.setdefault(step, {})[layer] = stats.mean(row["gate"] for row in rows)
    return dict(rates=chosen, replay=replay)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("reproduction"))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    path = args.out
    (path / "health").mkdir(parents=True, exist_ok=False)
    corpus()  # prefetch and verify before workers start
    with mp.get_context("spawn").Pool(args.workers) as pool:
        jobs = [("tune", m, s, lr, None) for m, grid in GRIDS.items() for lr in grid for s in TUNE]
        frozen = freeze(*collect(pool, jobs, path, "tune"))
        (path / "frozen.json").write_text(json.dumps(frozen, indent=2, sort_keys=True) + "\n")
        print("Frozen:", frozen["rates"], flush=True)
        jobs = [("test", m, s, lr, frozen["replay"] if m == "replay" else None)
                for m, lr in frozen["rates"].items() for s in TEST]
        collect(pool, jobs, path, "test")


if __name__ == "__main__":
    main()
