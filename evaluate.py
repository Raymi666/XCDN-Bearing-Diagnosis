"""CPU evaluation, fixed-weight masking controls, and optional post hoc probes."""
import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, r2_score
from sklearn.preprocessing import StandardScaler

from bearing_data import load_data, standardize
from xcdn import checkpoint, load_model


@torch.inference_mode()
def predict_logits(model, inputs):
    batches = [model(batch)[:3] for batch in torch.from_numpy(inputs).split(64)]
    return tuple(torch.cat(out).numpy() for out in zip(*batches))


def predict(model, inputs):
    fault, speed, adversary = predict_logits(model, inputs)
    return fault.argmax(1), speed, adversary.argmax(1)


@torch.inference_mode()
def extract_codes(model, inputs):
    batches = [model.codes(batch) for batch in torch.from_numpy(inputs).split(64)]
    return tuple(torch.cat(out).numpy() for out in zip(*batches))


def probes(codes, labels, rpm, bins, dev, test):
    # No gradients, parameter updates, or feedback to the trained network.
    result = {}
    for role, z, name, target in zip(("c", "d"), codes, ("domain", "class"), (bins, labels)):
        std = StandardScaler().fit(z[dev])
        clf = LogisticRegression(C=1, max_iter=5000).fit(std.transform(z[dev]), target[dev])
        result[f"probe_{name}_acc_from_z{role}"] = clf.score(std.transform(z[test]), target[test])
        a = np.column_stack([z, np.ones(len(z))])
        reg = 1e-6 * np.eye(a.shape[1])
        weights = np.linalg.solve(a[dev].T @ a[dev] + reg, a[dev].T @ rpm[dev])
        result[f"probe_r2_z{role}_to_rpm"] = r2_score(rpm[test], a[test] @ weights)
    return result


def masking(model, inputs, labels, rpm):
    for channel, name in enumerate(("vibration", "rpm")):
        masked = inputs.copy()
        masked[:, channel, :] = 0
        fault, speed, _ = predict(model, masked)
        yield name, int((fault == labels).sum()), float(np.mean((speed - rpm) ** 2))


def evaluate(path, weights, variant, fold, *, refit=False, audit=False):
    model = load_model(weights, variant, fold, refit=refit)
    raw, labels, dev, test = load_data(path, fold)
    x, rpm, bins = standardize(raw, dev)
    fault, speed, adversary = predict(model, x[test])
    print(f"{variant} | fold {fold} | {'new fit' if refit else 'study weights'}")
    print(f"Errors: {sum(fault != labels[test])}/{len(test)}")
    print(f"Macro-F1: {f1_score(labels[test], fault, average='macro'):.6f}")
    print(f"RPM head R2: {r2_score(rpm[test], speed):.6f}")
    print(f"Adversary accuracy: {np.mean(adversary == bins[test]):.6f}")
    if variant == "XCDN" and fold == 0:
        for name, hits, mse in masking(model, x[test], labels[test], rpm[test]):
            print(f"Mask {name}: {hits}/{len(test)} correct | standardized RPM MSE {mse:.6f}")
    if audit:
        print("Independent post hoc probes (c and d use the same features for Shared):")
        for name, value in probes(extract_codes(model, x), labels, rpm, bins, dev, test).items():
            print(f"{name}: {value:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("windows.npz"))
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--fold", type=int, choices=range(4), default=0)
    parser.add_argument("--variant", choices=["XCDN", "Shared"], default="XCDN")
    parser.add_argument("--probes", action="store_true")
    parser.add_argument("--refit", action="store_true", help="New local training run, not study weights")
    args = parser.parse_args()
    if args.refit and args.weights is None:
        parser.error("Specify the new checkpoint using --weights for --refit")
    weights = args.weights or checkpoint(args.variant, args.fold)
    torch.set_num_threads(2)
    evaluate(args.data, weights, args.variant, args.fold, refit=args.refit, audit=args.probes)
