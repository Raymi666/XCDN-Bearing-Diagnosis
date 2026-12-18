"""Small CPU checks; no study data, checkpoints or training required."""
import unittest
from statistics import mean

import numpy as np
import torch

from bearing_data import standardize, targets
from demo import scores
from train import joint_loss, reversal
from xcdn import configuration, Reverse, XCDN


class StudyTests(unittest.TestCase):
    def test_diagnosis(self):
        results = {m: (round(mean(f), 4), n) for m, f, n in scores()}
        self.assertEqual(results["XCDN"], (0.9984, 23))
        self.assertEqual(results["Shared"], (0.9986, 19))
        self.assertEqual(results["logistic"], (0.9997, 4))
        self.assertEqual(results["linear_svm"], (0.9989, 15))
        self.assertEqual(results["1nn"], (0.9878, 172))
        self.assertEqual([results[k + "_384"][1] for k in ("logistic", "linear_svm", "1nn")],
                         [2, 30, 159])

    def test_grouping(self):
        y, folds = targets()
        self.assertEqual(len(y), 14040)
        for f in range(4):
            self.assertEqual(sum(folds == f), 3510)
        for row in folds.reshape(36, 390):
            self.assertEqual(len(set(row)), 1)

    def test_scaling_uses_development_only(self):
        raw = np.random.default_rng(42).normal(size=(12, 256, 2)).astype(np.float32)
        first = standardize(raw, np.arange(9))
        raw[9:] += 10000
        second = standardize(raw, np.arange(9))
        for before, after in zip(first, second):
            np.testing.assert_array_equal(before[:9], after[:9])

    def test_reversal(self):
        x = torch.tensor([2.0], requires_grad=True)
        weight = torch.tensor([3.0], requires_grad=True)
        (Reverse.apply(x, 0.5) * weight).sum().backward()
        self.assertEqual(x.grad.item(), -1.5)
        self.assertEqual(weight.grad.item(), 2.0)
        self.assertEqual(reversal(0, 120, 10), 0)
        self.assertGreater(reversal(119, 120, 10), 0.99)

    def test_split_and_shared(self):
        torch.manual_seed(42)
        x = torch.randn(4, 2, 256)
        for variant in ("XCDN", "Shared"):
            cfg = configuration(variant, 0)
            net = XCDN(int(cfg["latent_dim"]), shared=(variant == "Shared"))
            net.decoder.requires_grad_(False)
            c, d = net.codes(x)
            self.assertEqual(c.shape, (4, 8 if variant == "XCDN" else 32))
            self.assertEqual(c is d, variant == "Shared")
            batch = (x, torch.arange(4) % 3, torch.randn(4), torch.arange(4))
            joint_loss(net, batch, cfg, alpha=0.5).backward()
            self.assertTrue(all(p.grad is None for p in net.decoder.parameters()))
            for block in (net.encoder, net.cause_clf, net.domain_reg, net.dom_disc):
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all()
                                    for p in block.parameters()))


if __name__ == "__main__":
    unittest.main()
