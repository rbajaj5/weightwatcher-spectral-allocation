# Can live weight spectra guide Muon?

This experiment measures stable rank with WeightWatcher during training and uses it to redistribute each hidden matrix update across singular directions. The primary endpoint is mean held-out character cross-entropy in nats after 500 steps of a small Transformer on Tiny Shakespeare. Lower is better.

We compare live feedback to separately tuned AdamW, Muon and fixed attenuation, plus a layer-specific time schedule learned on the tuning seeds. Only the live method reads the current weights through WeightWatcher. The replay control tests whether knowing the typical schedule suffices. All methods within each seed see the same initial weights and batches. Detailed design and exact grids are in [benchmark.py](benchmark.py).

## Run on Linux with Python 3.12

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.9.1+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py --workers 6 --out reproduction
python verify.py reproduction
```

The script checks the corpus hash before training. Use a fresh output directory for each run.
