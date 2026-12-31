"""Single-device FP32 Muon and norm-matched feedback in momentum coordinates."""
import math
import torch


def muon(x):
    """Five steps of the quintic Newton–Schulz iteration on the smaller Gram."""
    rows, cols = x.shape
    z = x.T if rows > cols else x
    z = z / (z.norm() + 1e-7)
    for _ in range(5):
        a = z @ z.T
        z = 3.4445 * z + (2.0315 * (a @ a) - 4.775 * a) @ z
    return (z.T if rows > cols else z) * math.sqrt(max(1, rows / cols))


def feedback(sr, initial_sr):
    """Keep at least 25% of the relative head coefficient."""
    if not all(math.isfinite(v) and v > 0 for v in (sr, initial_sr)):
        raise ValueError("stable ranks must be positive and finite")
    return 0.25 + 0.75 * min(1.0, sr / initial_sr)


def allocate(x, delta, gate, k=4):
    """Attenuate the pre-NS leading subspace. Preserve the step's Frobenius norm."""
    if not 0 < gate <= 1 or not 0 < k <= min(x.shape):
        raise ValueError("invalid gate or rank")
    if gate == 1:
        return delta
    tall = x.size(0) > x.size(1)
    z, d = (x.T, delta.T) if tall else (x, delta)
    # eigh is ascending. Use the Nesterov direction, since NS can reorder modes.
    u = torch.linalg.eigh(z @ z.T).eigenvectors[:, -k:]
    proposal = d + (gate - 1) * (u @ (u.T @ d))
    proposal = proposal * (d.norm() / proposal.norm().clamp_min(1e-30))
    return proposal.T if tall else proposal


class MatrixSteps:
    def __init__(self, layers):
        self.weights = {name: layer.weight for name, layer in layers.items()}
        self.buffers = {key: torch.zeros_like(w) for key, w in self.weights.items()}
        self.max_norm_error = 0.0
        self.changed = 0
        self.calls = 0

    @torch.no_grad()
    def step(self, lr, gates):
        for key, w in self.weights.items():
            m = self.buffers[key].lerp_(w.grad, 0.05)
            x = torch.lerp(w.grad, m, 0.95)
            base = muon(x)
            delta = allocate(x, base, gates[key])
            if gates[key] < 1:
                err = abs(float(delta.norm() / base.norm().clamp_min(1e-30)) - 1)
                self.max_norm_error = max(err, self.max_norm_error)
                self.changed += int(not torch.equal(delta, base))
            self.calls += 1
            w.mul_(1 - lr * 0.01).add_(delta, alpha=-lr)
