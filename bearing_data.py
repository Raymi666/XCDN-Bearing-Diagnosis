"""Ottawa bearing recordings: two-channel inputs, grouped folds and train-only scaling."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.fft import fft, fftshift
from scipy.io import loadmat
from scipy.signal import resample
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
WIDTH = 256
PER_RECORD = 390


def table(filename):
    with (ROOT / filename).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def records():
    rows = sorted(table("record_split.csv"), key=lambda r: int(r["record_id"]))
    if [int(r["record_id"]) for r in rows] != list(range(36)):
        raise ValueError("The split must contain exactly 36 distinct recording IDs.")
    if len({r["source_mat_file"] for r in rows}) != 36:
        raise ValueError("A recording occurs more than once.")
    return rows


def targets():
    rows = records()
    labels, folds = (np.repeat([int(r[key]) for r in rows], PER_RECORD)
                     for key in ("fault_label", "test_fold"))
    for f in range(4):
        if not np.array_equal(np.bincount(labels[folds == f]), [1170] * 3):
            raise ValueError(f"Unbalanced or invalid test set: fold {f}")
    return labels, folds


def recording(path):
    mat = loadmat(path, variable_names=["Channel_1", "Channel_2"])
    vib, enc = (mat[k].ravel().astype(np.float64) for k in ("Channel_1", "Channel_2"))
    if enc.size != vib.size or not np.isfinite([vib, enc]).all():
        raise ValueError(f"Invalid or misaligned channels in {path.name}")
    edges = np.flatnonzero((enc[:-1] < 2.0) & (enc[1:] >= 2.0))
    if edges.size < 2:
        raise ValueError(f"Too few encoder pulses in {path.name}")
    speeds = 60.0 / (1024 * np.diff(edges / 200_000))
    # Extend the first and last valid speed to the recording boundaries.
    rpm = np.repeat(speeds, np.diff(np.r_[0, edges[1:-1], vib.size]))
    length = vib.size // 20
    if length // WIDTH != PER_RECORD:
        raise ValueError(f"Expected 390 windows after resampling {path.name} to 10 kHz")

    def windows(signal):
        values = resample(signal, length).astype(np.float32)[:PER_RECORD * WIDTH]
        return values.reshape(PER_RECORD, WIDTH)

    # The original pipeline wrote float32 samples to decimal CSV and read as float64.
    x = windows(vib).astype(str).astype(np.float64)
    spectrum = fftshift(fft(resample(x, 2 * WIDTH, axis=1), axis=1), axes=1)
    return np.stack((np.abs(spectrum[:, :WIDTH]).astype(np.float32), windows(rpm)), axis=2)


def prepare(folder, destination):
    paths = {}
    for path in folder.rglob("*.mat"):
        if path.name in paths:
            raise ValueError(f"Ambiguous input: {path.name} occurs twice")
        paths[path.name] = path
    ordered = [r["source_mat_file"] for r in records()]
    missing = sorted(set(ordered) - paths.keys())
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} recordings, including {missing[0]}")
    data = np.concatenate([recording(paths[name]) for name in ordered])
    with destination.open("xb") as out:
        np.savez(out, X=data, source_files=ordered)
    print(f"Saved {data.shape} to {destination}")


def load_data(path, fold):
    labels, folds = targets()
    with np.load(path, allow_pickle=False) as cache:
        if cache["source_files"].tolist() != [r["source_mat_file"] for r in records()]:
            raise ValueError("File order differs from the study manifest")
        x = cache["X"]
    if x.shape != (len(labels), WIDTH, 2) or not np.isfinite(x).all():
        raise ValueError("Expected finite data of shape (14040, 256, 2)")
    dev, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
    if len(test) != 3510:
        raise ValueError("Invalid fold")
    return x, labels, dev, test


def standardize(raw, dev):
    scaled = raw.copy()
    for i in (0, 1):
        scaler = StandardScaler().fit(raw[dev, :, i].reshape(-1, 1))
        scaled[:, :, i] = scaler.transform(raw[:, :, i].reshape(-1, 1)).reshape(-1, WIDTH)
    rpm = scaled[:, :, 1].mean(axis=1)
    edges = np.quantile(rpm[dev], (0.25, 0.50, 0.75))
    return scaled.transpose(0, 2, 1).copy(), rpm, np.digitize(rpm, edges)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder with the 36 Ottawa MAT files")
    parser.add_argument("--out", type=Path, default=Path("windows.npz"))
    args = parser.parse_args()
    prepare(args.folder, args.out)
