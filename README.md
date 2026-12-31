# Can live weight spectra guide Muon?

**A fixed rule worked best in this small language-model experiment.** Reading WeightWatcher during training improved mean test loss by 0.043% over Muon and beat AdamW on all ten seeds. Replaying a schedule from two earlier runs did just as well within the resolution of the experiment. The evidence supports testing how the update is distributed across directions. It gives little reason to pay for live measurements with this particular rule.

[Audit checklist](AUDIT.md) · [Method and sources](METHOD.md) · [Per-seed scores](results/test.csv) · [Paired differences](results/paired.csv) · [WeightWatcher traces](results/health)

![Individual test losses and paired contrasts. Live feedback narrowly beats Muon and overlaps replay. Fixed attenuation has the lowest loss.](results/comparison.png)

## Held-out results

The benchmark trains a 111,360-parameter causal Transformer on Tiny Shakespeare for 500 steps, or 512,000 character targets per run. Each row summarizes the same ten fresh seeds. Lower loss is better. Each contrast subtracts the row's loss from live loss, so negative values favor live feedback.

| Method | Peak LR | Test loss, nats/char | Accuracy | Live minus row, paired 95% interval | Live wins |
|---|---:|---:|---:|---:|---:|
| Fixed gate 0.5, tuned LR | 0.045 | **2.008012** | 40.86% | +0.027647 [0.017678, 0.037616] | 0/10 |
| Fixed gate 0.5, same LR | 0.015 | 2.020895 | 40.69% | +0.014763 [0.009600, 0.019927] | 0/10 |
| Replay of tuning gates | 0.015 | 2.035451 | 40.28% | +0.000208 [−0.000076, 0.000491] | 3/10 |
| Live WeightWatcher feedback | 0.015 | 2.035659 | 40.28% | — | — |
| Muon | 0.015 | 2.036525 | 40.25% | −0.000866 [−0.001453, −0.000280] | 9/10 |
| AdamW | 0.009 | 2.289299 | 32.75% | −0.253640 [−0.261777, −0.245503] | 10/10 |

The intervals are pointwise paired t intervals over seeds. They condition on the dataset, model, token budget and rate selection. The replay interval crosses zero. This leaves the sign of its small difference unresolved. The fixed gate beat live feedback on every seed even at the same learning rate.

## What changed during training?

Every 25 steps, [WeightWatcher 0.7.7](diagnostics.py) measured the stable rank of eight hidden weight matrices. When a matrix's stable rank fell relative to initialization, we reduced the relative contribution of the four leading singular directions of its current Nesterov momentum. We rescaled the result to preserve the Frobenius norm of the Muon proposal before weight decay. The [update](optimizer.py) is an experimental rule. This is an independent implementation.

- Live feedback changed 32,625 of 40,000 hidden updates in the ten test runs. Maximum relative norm error was below 0.000001.
- The live gate averaged 0.9202 and ranged from 0.7024 to 1. The fixed gate of 0.5 suppressed leading directions more strongly. Its advantage may reflect the strength of suppression. These runs cannot isolate that effect from the choice of schedule.
- Replay averages the layer-by-layer gates from the two selected live tuning runs. Its mean absolute gate difference from live was 0.0265 on the test runs. It never reads a test run's weight spectrum.
- Median training time was 26.87 seconds for live feedback versus 22.16 for Muon. Diagnostics and their independent checks took a median 1.09 seconds in the live runs. The remaining cost includes computing the momentum subspace. Timings came from concurrent CPU workers and are approximate.

## Scope

There were 24 validation runs and 60 test runs. The [frozen choices](results/frozen.json) precede test evaluation in the [training script](benchmark.py). Each tuned method received a three-rate grid and two tuning seeds. AdamW and fixed attenuation selected the upper edge of their grids. The optimizer comparison is specific to those grids. Muon variants use AdamW for embeddings, positions, layer norms and readout. The study uses a single small character corpus and says little about larger LLMs, other training budgets or GPU throughput.

## Reproduce

Check the published data without ML dependencies, using Python 3.12 and a Linux shell from the repository root.

```sh
sha256sum -c SHA256SUMS
python verify.py results
python summarize.py results --check
```

Train on Linux x86-64 with Python 3.12. The original environment used 3.12.16, PyTorch 2.9.1+cpu and six single-threaded workers. The [data loader](model.py) downloads the corpus and checks its hash. WeightWatcher may print a CUDA fallback notice on CPU. Use a new output directory for a full replication.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.9.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest -v
python rerun.py --method live --seed 102
python benchmark.py --workers 6 --out reproduction
python summarize.py reproduction --plot
```

The single-run check compares all non-timing records and the final parameter digest. A local retrain of seed 102 matched exactly. Other CPUs, BLAS implementations and package versions can cause floating-point differences. The full reproduction writes its own summary so that differing scores remain visible.
