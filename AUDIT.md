# Independent audit brief

**Question for the reviewer.** Is there evidence that current weight measurements add value beyond a fixed attenuation or a replayed schedule? Separate evidence for the allocation rule from evidence for the feedback signal.

## Fast path

1. Start from the pinned commit. Run `sha256sum -c SHA256SUMS` in the repository root. These digests check file integrity against this snapshot. They cannot establish that a training run happened.
2. Run `python verify.py results` and `python summarize.py results --check` with Python 3.12.16. The first script checks coverage, paired input digests, selection, trace values, replay and update counts without importing the training code. The second recalculates estimates and checks the saved summary and contrasts.
3. Inspect [validation scores](results/tune.csv) independently. Minimize mean final validation loss over each grid. Reconstruct [replay](results/frozen.json) by averaging the gates for seeds 11 and 22 at rate 0.015 for each step and layer. Confirm there is no access to test outcomes when constructing it.
4. Join [held-out scores](results/test.csv) by seed. For each seed, subtract the control's CE from live CE before averaging. Recompute the standard error over the ten differences. Check [paired.csv](results/paired.csv) and [summary.csv](results/summary.csv). Contrast against both fixed controls and replay before attributing anything to live measurements.
5. Follow the [installation instructions](README.md#reproduce). Run `python -m unittest -v` and `python rerun.py --method live --seed 102`. Change the method to `muon`, `replay`, `fixed`, `fixed_matched` or `adamw` for another check. Use a full independent retrain to validate the complete table.

## Questions worth challenging

- Does [measure](diagnostics.py) obtain each stable rank from WeightWatcher and independently verify the same matrix? Does [the loop](benchmark.py) use the reading before the following block of updates?
- Is the leading subspace computed from the pre-orthogonalization Nesterov direction? Does [allocation](optimizer.py) preserve the current step norm before weight decay? Check both rectangular orientations against [the scalar SVD oracle](test_optimizer.py).
- Do any training windows cross into evaluation data? Does [causal attention](model.py) leak future tokens? Confirm the test and validation streams are each scored over 111,488 next-character targets.
- How much of the fixed rule's advantage could come from its stronger suppression? A useful follow-up would vary suppression strength independently of live versus frozen gates on fresh data, include a new matched-strength control, expand the rate grids and measure compute-matched performance.
- The uncertainty intervals cover seed variation conditional on the selected rates. Does the interpretation overstate the evidence given one dataset, two tuning seeds, multiple comparisons and the small effect over Muon?

## Evidence inventory

| Files | Contents |
|---|---|
| [tune.csv](results/tune.csv), [test.csv](results/test.csv) | Final loss, accuracy, timing, modified update counts, norm error and SHA-256 digests for initial parameters, batch starts and final parameters |
| [tune_curve.csv](results/tune_curve.csv), [test_curve.csv](results/test_curve.csv) | Training cross-entropy in successive 50-step blocks |
| [health](results/health) | 16 live trajectories, each with 20 measurements of eight layers |
| [frozen.json](results/frozen.json) | Learning rates and 160 replay coefficients |
| [checks.txt](results/checks.txt) | Unit test, consistency and single-run reproduction output |

No training data, private material or serialized model weights are needed in this repository. Model digests follow PyTorch parameter order using contiguous CPU tensor bytes. Batch digests cover the contiguous int64 window-start array.
