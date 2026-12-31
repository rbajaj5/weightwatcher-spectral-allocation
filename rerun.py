"""Replay one completed test run, checking outputs and the final parameter digest."""
import argparse
import csv
import json
from pathlib import Path

from benchmark import single


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=102)
    p.add_argument("--method", default="live")
    p.add_argument("--results", type=Path, default=Path("results"))
    args = p.parse_args()
    root = args.results
    spec = json.loads((root / "frozen.json").read_text())
    lr = spec["rates"][args.method]
    with (root / "test.csv").open() as f:
        ref, = [row for row in csv.DictReader(f)
                if int(row["seed"]) == args.seed and row["method"] == args.method]
    replay = spec["replay"] if args.method == "replay" else None
    row, samples, curve = single(("test", args.method, args.seed, lr, replay))
    print("Cross-entropy, recorded and rerun", ref["ce"], row["ce"])
    errors = [k for k in ref if k not in ("train_s", "ww_s") and str(row[k]) != ref[k]]
    for filename, rows in [(root / "test_curve.csv", curve),
                           (root / "health" / f"test-{args.seed}-{lr}.csv", samples)]:
        if not rows:
            continue
        with filename.open() as f:
            recorded = [r for r in csv.DictReader(f) if r.get("method", args.method) == args.method
                        and int(r.get("seed", args.seed)) == args.seed]
        if recorded != [{k: str(v) for k, v in r.items()} for r in rows]:
            errors.append(filename.name)
    if errors:
        raise SystemExit(f"Exact reproduction differs in {errors}. Check packages, CPU and BLAS.")
    print("PASS: all non-timing fields and traces match. Final SHA-256", row["final_sha256"])


if __name__ == "__main__":
    main()
