"""Integrated Gradients and Kernel SHAP on the three reference-fold latent heads."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from captum.attr import IntegratedGradients
import shap

from bearing_data import load_data, standardize
from evaluate import extract_codes
from xcdn import checkpoint, load_model


def attribute(head, codes, labels, method, indices):
    if method == "IG":
        ig = IntegratedGradients(head)
        blocks = []
        for start in range(0, len(codes), 128):
            part = slice(start, start + 128)
            target = 0 if labels is None else torch.from_numpy(labels[part])
            blocks.append(ig.attribute(
                torch.from_numpy(codes[part]), baselines=0.0, target=target,
                n_steps=64, internal_batch_size=256
            ).detach().numpy())
        values = np.concatenate(blocks)
    else:
        @torch.no_grad()
        def predict(x):
            out = head(torch.as_tensor(x, dtype=torch.float32))
            return (out if labels is None else out.softmax(1)).numpy()

        z = codes[indices]
        background = np.zeros_like(z[:1])
        values = shap.KernelExplainer(predict, background).shap_values(
            z, nsamples=200, silent=True
        )
        # Each window explains the output associated with its true class or bin.
        labels = None if labels is None else labels[indices]
        target = 0 if labels is None else labels
        values = values[np.arange(len(z)), :, target]

    if labels is None:
        yield "all", len(values), np.abs(values).mean(0)
    else:
        for group in np.unique(labels):
            subset = values[labels == group]
            yield int(group), len(subset), np.abs(subset).mean(0)


def explain(path, weights, method):
    model = load_model(weights, "XCDN", 0)
    raw, labels, dev, test = load_data(path, 0)
    x, _, bins = standardize(raw, dev)
    zc, zd = extract_codes(model, x[test])
    rng = np.random.RandomState(123)
    np.random.seed(42)
    for name, head, code, target in [
        ("fault", model.cause_clf, zc, labels[test]),
        ("rpm", model.domain_reg, zd, None),
        ("adversary", model.dom_disc, zc, bins[test]),
    ]:
        selected = rng.choice(len(test), size=300, replace=False)
        for group, n, means in attribute(head, code, target, method, selected):
            yield (method, name, group, n, *means)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("windows.npz"))
    parser.add_argument("--weights", type=Path, default=checkpoint("XCDN", 0))
    parser.add_argument("--method", choices=["IG", "SHAP"], default="IG")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows = list(explain(args.data, args.weights, args.method))
    with args.out.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "head", "group", "n", *(f"z{i}" for i in range(8))])
        writer.writerows(rows)
    print(f"Saved mean absolute latent attributions to {args.out}")
