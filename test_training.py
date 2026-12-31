"""Integration checks for causality, diagnostics and a live change in the update."""
import unittest
import torch
from diagnostics import measure
from model import LM, CONTEXT
from optimizer import MatrixSteps


class TestTraining(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2027)
        torch.set_num_threads(1)
        self.model = LM(65)

    def test_no_future_context(self):
        tok = torch.randint(65, (2, CONTEXT))
        future = tok.clone()
        future[:, 20:] = (future[:, 20:] + 1) % 65
        torch.testing.assert_close(self.model(tok)[:, :20], self.model(future)[:, :20])

    def test_measurement_changes_only_target_gate(self):
        layers = self.model.hidden()
        init = {}
        gates, rows = measure(layers, init, 0)
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(g == 1 for g in gates.values()))
        w = layers["b0_qkv"].weight
        with torch.no_grad():
            w[0].mul_(20)
        before = w.detach().clone()
        gates, _ = measure(layers, init, 25)
        self.assertTrue(torch.equal(before, w))
        self.assertEqual([k for k, g in gates.items() if g != 1], ["b0_qkv"])
        for layer in layers.values():
            layer.weight.grad = torch.randn_like(layer.weight)
        steps = MatrixSteps(layers)
        steps.step(0.01, gates)
        self.assertEqual(steps.changed, 1)
        self.assertLess(steps.max_norm_error, 2e-5)


if __name__ == "__main__":
    unittest.main()
