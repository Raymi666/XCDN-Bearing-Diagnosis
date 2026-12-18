# XCDN-Bearing-Diagnosis

**How much speed information remains in a representation trained to diagnose a bearing fault?** This project studies that question on the University of Ottawa variable-speed bearing recordings.

Research code for *Explainable Cause–Context Disentanglement Network for Bearing Fault Diagnosis under Variable-Speed Conditions*, by Raymi Vásquez, Viviana Meruane and Enrique López.

## Start in 10 seconds

From this folder, with Python 3.10 or 3.11:

```bash
python demo.py
```

No packages, data download, GPU or weights are needed. This recomputes diagnosis metrics from **archived prediction counts** by recording. It does not run the network. For confusion matrices and individual recordings, open [inspection.ipynb](inspection.ipynb) in Jupyter. In Colab, upload the notebook and the three CSV files it reads to the same runtime.

| Model | Mean macro-F1 | Sample SD | Errors / 14,040 |
|:--|--:|--:|--:|
| XCDN | 0.9984 | 0.0016 | 23 |
| Shared code | 0.9986 | 0.0013 | 19 |
| PCA + logistic regression | 0.9997 | 0.0002 | 4 |
| PCA + linear SVM | 0.9989 | 0.0012 | 15 |
| PCA + 1-NN | 0.9878 | 0.0065 | 172 |

Each fold tests nine complete recordings, three per class. Each recording contributes 390 non-overlapping windows to exactly one test fold. Macro-F1 is computed separately per fold before averaging. These are new recordings from one rig, not unseen machines or held-out speed profiles. Windows are not independent experimental replicates.

## What the model does

1. Pretrain a convolutional autoencoder to reconstruct two channels: a centered vibration spectrum and a synchronized RPM trace.
2. Freeze the **decoder parameters**, not the encoder. Decoder batch-normalization statistics can still update. Split the code into diagnostic `z_c` and contextual `z_d`. The classifier reads `z_c`; the speed regressor reads `z_d`. An adversary learns RPM bins from `z_c`. Gradient reversal changes the sign only on the encoder side.
3. After training, use independent probes to measure residual information. They never update the network. A high diagnostic score by itself does not establish independence.

The Shared control routes the same full code to all heads and **retains the adversary**. It is not a no-adversary experiment. The reference network uses 16 latent coordinates (8 + 8); the other XCDN folds use 32 (16 + 16).

## Run on the recordings

Install the tested dependencies in a clean environment. The commands below use a POSIX shell. On Windows, activate with `.venv\\Scripts\\activate`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
```

Download and extract the [original bearing dataset by Huang and Baddour](https://data.mendeley.com/datasets/v43hmbwxpm). Supply the directory containing the 36 MAT files named in [record_split.csv](record_split.csv). Raw signals are not redistributed here.

```bash
python bearing_data.py /path/to/ottawa
python controls.py --fold 0
```

The first command creates `windows.npz` without overwriting an existing file. The two inputs are resampled from 200 kHz to 10 kHz. Each 256-sample vibration window is resampled to 512 points before the FFT; the first 256 magnitudes after the frequency shift are retained. These are not the usual one-sided FFT bins. The RPM trace remains in the time domain. Class labels: 0 healthy, 1 inner race, 2 outer race.

The conventional controls fit scaling and 32-component PCA on development data only. The 384-feature check drops the first 128 vibration magnitudes while retaining all RPM samples.

### Replay the original networks

Original checkpoints are separate from the source code and available from the corresponding author on request. Extract them next to the scripts or pass `--weights PATH`. Every study checkpoint is checked against its SHA-256 in [final_models.csv](final_models.csv) before tensor loading. The fold and architecture must match. Use the same recording manifest for both variants.

```bash
python evaluate.py --fold 0 --probes
python evaluate.py --variant Shared --fold 0
for fold in 0 1 2 3; do python evaluate.py --fold "$fold"; done
```

For XCDN fold 0, expect 3,507 correct diagnoses out of 3,510. Masking vibration leaves 1,290 correct; masking RPM leaves 3,384. Masking sets a channel to its development-set mean after standardization, without changing weights or speed targets.

[head_and_probe_scores.csv](head_and_probe_scores.csv) contains the original scores. Refit probes can differ slightly across numerical environments. A CPU check of the fold-0 RPM-bin probe from `z_c` differed from the archived score by one correct window. That probe is distinct from the adversary used during training.

### Explain the reference fold

```bash
python -m pip install -r requirements-xai.txt
python explain.py --method IG --out ig.csv
python explain.py --method SHAP --out shap.csv
```

The outputs are mean absolute contributions by latent coordinate, not raw-signal attributions. Integrated Gradients uses a zero baseline and 64 steps; the categorical targets are logits. Kernel SHAP uses probabilities, a zero background and 200 coalition samples for 300 test windows per head. Head-specific samples are drawn sequentially from seed 123. Both methods explain standardized mean speed for the regressor. Numerical results can vary; do not compare attribution magnitudes across output scales.

### Fit a new model (optional, compute-intensive)

```bash
python train.py --fold 0 --out runs/refit0.pth
python evaluate.py --fold 0 --refit --weights runs/refit0.pth
```

This is a reimplementation of the final fit with the selected hyperparameters, not the historical training script. It uses the 27 development recordings, Adam, batches of 64, fit seed 1041 and 120 joint epochs. It does not repeat the inner random search or guarantee identical weights. Use `--variant Shared` on both commands for the shared-code control. A new fit must be labelled as such.

## Scope and citation

The prediction counts, split identifiers and score tables are derived from the study runs. The study uses one reference fold and three additional folds, not five. The CPU replay from the raw recordings matched the archived fault predictions for all eight neural checkpoints and all conventional controls in the tested environment. No new training results are included.

Software citation metadata: [CITATION.cff](CITATION.cff). Please cite the original measurements separately. The preceding [LATAM-SHM conference contribution](https://doi.org/10.58286/32435) is distinct from this manuscript and software.

**Private review draft.** No public release or redistribution license has been issued. For proposed changes, include the fold, variant, environment and a minimal test. Keep checkpoint-specific results separate from new experiments.
