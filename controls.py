"""Conventional classifiers on the same recordings as XCDN."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from bearing_data import load_data


def controls(raw, labels, dev, test, width):
    flat = raw.reshape(len(labels), 512)
    if width == 384:
        # Only the first 128 vibration coefficients are removed. Keep every RPM sample.
        flat = np.concatenate([raw[:, :128, 1], flat[:, 256:]], axis=1)
    scaler = StandardScaler().fit(flat[dev])
    pca = PCA(n_components=32, svd_solver="randomized", random_state=42)
    train = pca.fit_transform(scaler.transform(flat[dev]))
    holdout = pca.transform(scaler.transform(flat[test]))
    classifiers = {
        "logistic": LogisticRegression(C=1, solver="lbfgs", max_iter=3000, random_state=42),
        "linear_svm": LinearSVC(C=1, random_state=42, max_iter=10000),
        "1nn": KNeighborsClassifier(n_neighbors=1, metric="euclidean", n_jobs=1),
    }
    for name, clf in classifiers.items():
        yield name, clf.fit(train, labels[dev]).predict(holdout)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("windows.npz"))
    parser.add_argument("--fold", type=int, choices=range(4), default=0)
    args = parser.parse_args()
    x, y, dev, test = load_data(args.data, args.fold)
    for width in (512, 384):
        for name, pred in controls(x, y, dev, test, width):
            f1 = f1_score(y[test], pred, average="macro")
            print(f"{width} {name:<12} errors={sum(pred != y[test]):3d} macro-F1={f1:.6f}")
