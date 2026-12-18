"""Evaluate XCDN and the Shared control across four outer folds on CPU."""
import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, r2_score

from bearing_data import PER_RECORD, load_data, prepare, standardize, table
from evaluate import masking, predict_logits
from xcdn import checkpoint, load_model


def check_adversary(logits, targets, reference_accuracy, strict=False):
    # Bound the possible change in hits when the true bin and best rival nearly tie.
    actual = int(np.sum(logits.argmax(1) == targets))
    reference = round(reference_accuracy * len(targets))
    if actual == reference:
        return None
    other = logits.copy()
    other[np.arange(len(targets)), targets] = -np.inf
    correct = logits[np.arange(len(targets)), targets]
    rival = other.max(axis=1)
    tied = np.isclose(correct, rival, rtol=1e-5, atol=1e-6)
    candidates = tied & ((logits.argmax(1) == targets) == (actual > reference))
    message = f"RPM adversary: {actual}/{len(targets)} correct, reference {reference}/{len(targets)}"
    if strict or abs(actual - reference) > candidates.sum():
        raise AssertionError(message)
    return f"{message}. Difference consistent with near-tied logits."


def replay(path, strict=False):
    reference = {(r["model"], int(r["fold"])): r for r in table("head_and_probe_scores.csv")}
    warnings = 0
    counts = {(r["model"], int(r["record_id"])): [int(r[f"pred_{k}"]) for k in range(3)]
              for r in table("predicted_counts.csv")}
    for fold in range(4):
        raw, labels, dev, test = load_data(path, fold)
        x, rpm, bins = standardize(raw, dev)
        for variant in ("XCDN", "Shared"):
            model = load_model(checkpoint(variant, fold), variant, fold)
            logits, speed, adv = predict_logits(model, x[test])
            fault = logits.argmax(1)
            scores = {
                "test_accuracy": np.mean(fault == labels[test]),
                "test_macro_f1": f1_score(labels[test], fault, average="macro"),
                "rpm_head_r2": r2_score(rpm[test], speed),
            }
            run = f"{variant} fold {fold}"
            for key, value in scores.items():
                np.testing.assert_allclose(value, float(reference[variant, fold][key]),
                                           atol=5e-6, rtol=0, err_msg=f"{run}: {key}")
            ids = test // PER_RECORD
            for record_id in np.unique(ids):
                actual = np.bincount(fault[ids == record_id], minlength=3)
                np.testing.assert_array_equal(actual, counts[variant, record_id],
                                              err_msg=f"{run}: record {record_id}")
            errors = np.count_nonzero(fault != labels[test])
            print(f"{run}: {errors} errors, macro-F1 {scores['test_macro_f1']:.6f}, "
                  f"RPM R2 {scores['rpm_head_r2']:.6f}", flush=True)
            note = check_adversary(adv, bins[test],
                                    float(reference[variant, fold]["test_domain_acc_internal"]), strict)
            if note:
                print(f"  WARNING: {note}")
                warnings += 1
            if variant == "XCDN" and fold == 0:
                for channel, hits, mse in masking(model, x[test], labels[test], rpm[test]):
                    target = {"vibration": 1290, "rpm": 3384}[channel]
                    np.testing.assert_equal(hits, target)
                    print(f"  Mask {channel}: {hits} correct, RPM MSE {mse:.6f}")
    print("PASS: XCDN and Shared verified across 4 folds each for fault diagnosis and RPM regression.")
    print(f"RPM adversary: exact hit counts in {8 - warnings}/8 runs; warnings: {warnings}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="Ottawa version 1 ZIP or folder of MAT files")
    parser.add_argument("--data", type=Path, default=Path("windows.npz"), help="Window cache")
    parser.add_argument("--strict", action="store_true", help="Require exact adversary hit counts too")
    args = parser.parse_args()
    if args.raw:
        if args.data.exists():
            parser.error("Cache exists. Omit --raw to replay, or use --data NEW_PATH.")
        prepare(args.raw, args.data)
    elif not args.data.is_file():
        parser.error("No cache. Use --raw with the original ZIP or the extracted folder.")
    torch.set_num_threads(2)
    replay(args.data, args.strict)
