"""Independent checks for the matrix update and its feedback rule."""

import math
import unittest

import torch

from optimizer import allocate, feedback, muon


SHAPES = ((9, 17), (17, 9), (9, 9))


def sample(shape, seed=310):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def reference(x, gate=1.0, k=4):
    """Apply Muon's polynomial to scalar singular values in double precision."""
    u, s, vh = torch.linalg.svd(x.double(), full_matrices=False)
    s = s / (s.norm() + 1e-7)
    for _ in range(5):
        s = 3.4445 * s - 4.775 * s**3 + 2.0315 * s**5
    # Keep the order of x's singular values, even if the polynomial reorders them.
    allocated = s.clone()
    allocated[:k] *= gate
    allocated *= s.norm() / allocated.norm().clamp_min(1e-30)
    scale = math.sqrt(max(1, x.size(0) / x.size(1)))
    return ((u * allocated) @ vh * scale).float()


class TestMuon(unittest.TestCase):
    def test_fp64_svd_oracle(self):
        for shape in SHAPES:
            with self.subTest(shape=shape):
                x = sample(shape)
                torch.testing.assert_close(muon(x), reference(x), atol=2e-5, rtol=2e-5)

    def test_native_pytorch_update(self):
        # Torch 2.9.1 computes the polynomial in BF16 with a clamped denominator.
        # This is a coarse cross-check. The FP64 oracle above is the strict test.
        for shape in SHAPES:
            with self.subTest(shape=shape):
                x = sample(shape)
                p = torch.nn.Parameter(torch.zeros_like(x))
                opt = torch.optim.Muon([p], lr=1.0, momentum=0.0, nesterov=False,
                                       weight_decay=0.0, eps=1e-7, ns_steps=5)
                p.grad = x.clone()
                opt.step()
                relative_error = (muon(x) + p.detach()).norm() / p.detach().norm()
                self.assertLess(relative_error.item(), 0.05)

    def test_reallocate_original_leading_modes(self):
        for shape in SHAPES:
            for gate, k in [(0.25, 4), (0.62, 2), (1.0, 4)]:
                with self.subTest(shape=shape, gate=gate, k=k):
                    x = sample(shape)
                    delta = muon(x)
                    before = delta.norm()
                    actual = allocate(x, delta, gate, k=k)
                    torch.testing.assert_close(actual.norm(), before, atol=1e-5, rtol=1e-6)
                    torch.testing.assert_close(actual, reference(x, gate, k),
                                               atol=3e-5, rtol=3e-5)

    def test_orthogonal_equivariance(self):
        x = sample((9, 17))
        left = torch.linalg.qr(sample((9, 9), 33)).Q
        right = torch.linalg.qr(sample((17, 17), 34)).Q
        y = left @ x @ right
        actual = allocate(y, muon(y), 0.4)
        expected = left @ allocate(x, muon(x), 0.4) @ right
        torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)

    def test_zero_update(self):
        x = torch.zeros(9, 17)
        torch.testing.assert_close(muon(x), x)
        torch.testing.assert_close(allocate(x, muon(x), 0.25), x)


class TestFeedback(unittest.TestCase):
    def test_rank_ratio_and_saturation(self):
        for sr, initial, expected in [(1, 8, 0.34375), (4, 8, 0.625),
                                      (8, 8, 1.0), (12, 8, 1.0)]:
            self.assertAlmostEqual(feedback(sr, initial), expected)

    def test_malformed_measurements_fail(self):
        for bad in (0, -1, math.inf, -math.inf, math.nan):
            for args in ((bad, 2), (2, bad)):
                with self.subTest(args=args), self.assertRaises(ValueError):
                    feedback(*args)


if __name__ == "__main__":
    unittest.main()
