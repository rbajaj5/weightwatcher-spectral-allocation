"""Measure live weights through WeightWatcher. Verify every matrix independently."""
import math
import torch
import weightwatcher as ww
from optimizer import feedback


@torch.no_grad()
def measure(layers, initial, step):
    table = ww.WeightWatcher(model=layers).analyze(
        plot=False, min_evals=50, svd_method="accurate", randomize=False)
    if sorted(table.longname) != sorted(layers.keys()):
        raise RuntimeError("missing, duplicate or unexpected matrix")
    rows, gates = [], {}
    for record in table.itertuples():
        name = record.longname
        weight = layers[name].weight
        sv = torch.linalg.svdvals(weight.double())
        check = float((sv / sv[0]).square().sum())
        sr = float(record.stable_rank)
        if not math.isclose(sr, check, rel_tol=2e-5):
            raise RuntimeError(f"invalid WeightWatcher stable rank for {name}")
        if step == 0:
            initial[name] = sr
        gates[name] = feedback(sr, initial[name])
        rows.append(dict(step=step, layer=name, stable_rank=sr, svd_check=check,
                         gate=gates[name], alpha=record.alpha, D=record.D,
                         tail=record.num_pl_spikes, status=record.status))
    return gates, rows
