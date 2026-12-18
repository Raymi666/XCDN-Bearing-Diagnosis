"""Small CPU checks using the bundled checkpoints, without raw data or training."""
import unittest
from statistics import mean

import numpy as np
import torch

from bearing_data import standardize, targets
from demo import scores
from reproduce import check_adversary
from train import joint_loss, reversal
from xcdn import checkpoint, configuration, load_model, Reverse, XCDN


class StudyTests(unittest.TestCase):
    def test_adversary_differences_are_explicit(self):
        y = np.array([1])
        near = np.array([[1.0, 1.0000005]])
        self.assertIsNone(check_adversary(near, y, 1.0))
        self.assertIn("reference 0/1", check_adversary(near, y, 0.0))
        with self.assertRaises(AssertionError):
            check_adversary(near, y, 0.0, strict=True)
        with self.assertRaises(AssertionError):
            check_adversary(np.array([[1.0, 2.0]]), y, 0.0)

    @torch.inference_mode()
    def test_all_checkpoints(self):
        x = torch.linspace(-1, 1, 2 * 256).reshape(1, 2, 256)
        for variant in ("XCDN", "Shared"):
            for fold in range(4):
                with self.subTest(variant=variant, fold=fold):
                    model = load_model(checkpoint(variant, fold), variant, fold)
                    outputs = model(x, reconstruct=True)
                    self.assertEqual([tuple(t.shape) for t in outputs],
                                     [(1, 3), (1,), (1, 4), (1, 2, 256)])
                    self.assertTrue(all(t.isfinite().all() for t in outputs))

    def test_mismatched_checkpoint_rejected(self):
        with self.assertRaisesRegex(ValueError, "Expected the study checkpoint"):
            load_model(checkpoint("Shared", 0), "XCDN", 0)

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
