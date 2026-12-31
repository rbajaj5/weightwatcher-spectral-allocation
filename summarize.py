"""Recompute paired estimates from raw records. Plotting is optional."""
import argparse
import csv
import io
import math
from pathlib import Path
from statistics import mean, stdev, median

from verify import verify, TEST

# Student t quantile at .975 with 9 df. All intervals are pointwise.
CRITICAL = 2.2621571628540993
NAMES = {"live": "Live feedback", "muon": "Muon", "fixed": "Fixed (tuned)",
         "fixed_matched": "Fixed (same LR)", "replay": "Replay", "adamw": "AdamW",
         "muon_matched": "Muon (same LR)"}


def interval(values):
    if len(values) != 10:
        raise ValueError("expected ten independent seeds")
    margin = CRITICAL * stdev(values) / math.sqrt(len(values))
    return mean(values) - margin, mean(values) + margin


def as_csv(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def analyze(root):
    with (root / "test.csv").open() as f:
        run = {(r["method"], int(r["seed"])): r for r in csv.DictReader(f)}
    methods = sorted(set(m for m, _ in run))
    def column(m, field):
        return [float(run[m, s][field]) for s in TEST]
    scores = {m: column(m, "ce") for m in methods}
    deltas = {m: [a - b for a, b in zip(scores["live"], scores[m])]
              for m in methods if m != "live"}
    pairs = [dict(seed=s, **{f"live_minus_{m}": v[i] for m, v in deltas.items()})
             for i, s in enumerate(TEST)]
    result = []
    for m in sorted(methods, key=lambda k: mean(scores[k])):
        v = scores[m]
        row = dict(method=m, lr=run[m, TEST[0]]["lr"], ce=mean(v), sd=stdev(v),
                   perplexity=math.exp(mean(v)), accuracy=mean(column(m, "accuracy")),
                   median_train_s=median(column(m, "train_s")))
        if m != "live":
            d = deltas[m]
            lo, hi = interval(d)
            row.update(live_minus_method=mean(d), low=lo, high=hi,
                       live_wins=sum(x < 0 for x in d))
        else:
            row.update(live_minus_method="", low="", high="", live_wins="")
        result.append(row)
    return result, pairs, scores, deltas


def plot(root, results, scores, deltas):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    ink, quiet, teal, blue = "#132E44", "#466178", "#007969", "#4069A9"
    mpl.rcParams.update({"font.family":"DejaVu Sans", "font.size":11,
                         "text.color":ink, "axes.labelcolor":quiet,
                         "xtick.color":quiet, "ytick.color":ink})
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios":[1.18, 1]})
    fig.subplots_adjust(left=.128, right=.965, top=.725, bottom=.213, wspace=.34)
    fig.text(.021,.905,"Does live spectral feedback help?", fontsize=21, weight="bold")
    fig.text(.022,.842,"Tiny Shakespeare   /   111,360 parameters   /   512,000 training characters per run   /   10 paired seeds",color=quiet)
    for idx, ax in enumerate(axes):
        names = [r["method"] for r in results] if idx == 0 else ["muon", "replay"]
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DEE7EA", linewidth=0.9)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.set_ylim(len(names)-.45,-.55)
        ax.set_yticks(range(len(names)),[NAMES[m] for m in names])
        for i,m in enumerate(names):
            vals = scores[m] if not idx else [1000*x for x in deltas[m]]
            col = teal if m=="live" or idx else blue
            ax.scatter(vals, [i+(j-4.5)*(.068 if idx else .047) for j in range(10)], s=25, color=col, alpha=.45, lw=0)
            if idx:
                low, high = interval(vals)
                ax.plot([low,high],[i,i],lw=3,color=ink)
            ax.scatter([mean(vals)],[i],marker="D",color=ink,s=48,edgecolors="white",linewidth=.8,zorder=5)
        ax.set_title(["Test loss by method", "Live minus Muon or replay"][idx],
                     loc="left",fontsize=13,weight="bold",pad=13)
        if idx:
            ax.axvline(0,color=quiet,lw=1.1,ls="--")
            ax.set_xlabel("Millinats per character    ·    Negative favors live",labelpad=10)
        else:
            ax.set_xlabel("Nats per character    ·    Lower is better",labelpad=10)
            ax.set_xticks([2,2.05,2.10,2.15,2.20,2.25,2.30])
    fig.text(.022,.037,"Dots show individual seeds. Diamonds show means. Lines show paired 95% t intervals across seeds, conditional on the chosen rates.",color=quiet, fontsize=10)
    fig.savefig(root / "comparison.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path, nargs="?", default=Path("results"))
    p.add_argument("--check", action="store_true")
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()
    verify(args.results)
    rows, pairs, scores, deltas = analyze(args.results)
    for filename, content in [("summary.csv", as_csv(rows)), ("paired.csv", as_csv(pairs))]:
        path = args.results / filename
        if args.check:
            if path.read_text() != content:
                raise SystemExit(f"Mismatch in {filename}. Recompute with Python 3.12.16.")
        else:
            path.write_text(content)
    print(as_csv(rows))
    if args.plot:
        plot(args.results, rows, scores, deltas)
