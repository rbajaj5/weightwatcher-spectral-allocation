# WeightWatcher traces

Each CSV is one live run. The name gives the split, seed and peak hidden learning rate. Each group of eight rows measures the current hidden weights before the next 25 steps. The first group supplies the reference stable ranks.

The update uses only stable_rank and its initial value to compute gate. The independent SVD check, power-law exponent alpha, KS distance D, fitted tail count and fit status are recorded for auditing. A successful fit does not establish a power law.
