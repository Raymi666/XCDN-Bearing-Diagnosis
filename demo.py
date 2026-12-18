"""Recompute diagnosis metrics from per-record counts. Python standard library only."""
import csv
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
METHODS = ("XCDN", "Shared", "logistic", "linear_svm", "1nn",
           "logistic_384", "linear_svm_384", "1nn_384")


def rows(filename):
    with (ROOT / filename).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def scores():
    records = {int(r["record_id"]): r for r in rows("record_split.csv")}
    if set(records) != set(range(36)) or len({r["source_mat_file"] for r in records.values()}) != 36:
        raise ValueError("Expected 36 recordings")
    counts = {}
    for row in rows("predicted_counts.csv"):
        key = (row["model"], int(row["record_id"]))
        pred = [int(row[f"pred_{k}"]) for k in range(3)]
        if key in counts or sum(pred) != 390 or min(pred) < 0:
            raise ValueError(f"Invalid counts: {key}")
        counts[key] = pred
    for method in METHODS:
        f1, errors = [], 0
        for fold in range(4):
            matrix = [[0] * 3 for _ in range(3)]
            for i, record in records.items():
                if int(record["test_fold"]) != fold:
                    continue
                label = int(record["fault_label"])
                for k, n in enumerate(counts[method, i]):
                    matrix[label][k] += n
            if [sum(line) for line in matrix] != [1170, 1170, 1170]:
                raise ValueError(f"Invalid split for fold {fold}")
            errors += 3510 - sum(matrix[k][k] for k in range(3))
            f1.append(mean(2 * matrix[k][k] / (sum(matrix[k]) + sum(col))
                           for k, col in enumerate(zip(*matrix))))
        yield method, f1, errors


if __name__ == "__main__":
    print("Archived test predictions | 36 recordings | 14,040 windows | no training")
    print(f"{'Method':<17}  Fold 0  Fold 1  Fold 2  Fold 3    Mean      SD  Errors")
    for method, values, errors in scores():
        print(f"{method:<17}", *(f"{v:7.4f}" for v in values),
              f"{mean(values):7.4f} {stdev(values):7.4f} {errors:7d}")
    print("Shared retains the adversary. The suffix _384 denotes a feature sensitivity check.")
