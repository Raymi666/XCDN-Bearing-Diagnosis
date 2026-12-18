# XCDN-Bearing-Diagnosis

**How much speed information remains in a representation trained to diagnose a bearing fault?** This project studies that question on the University of Ottawa variable-speed bearing recordings.

Research code for *Explainable Cause–Context Disentanglement Network for Bearing Fault Diagnosis under Variable-Speed Conditions*, by Raymi Vásquez, Viviana Meruane and Enrique López.

## Quick start

The study compares **XCDN, the proposed model, with Shared, its shared-code control**. Both use the same four outer folds (0–3). Each training run produces one checkpoint (a file containing learned weights), for a total of eight files.

| Configuration | Latent representation | Checkpoints |
|:--|:--|:--|
| XCDN (proposed) | Separate diagnostic and contextual codes | 4, one per fold |
| Shared (control) | One code shared by all heads | 4, one per fold |

Both configurations retain the RPM adversary. The conventional classifiers and post hoc probes are separate analyses and are not included in the [eight checkpoint files](checkpoints/).

No training, GPU, or separate weights download is needed. The repository is private: use an account with access. Select **Code > Download ZIP**, extract it, and open a terminal in the folder containing this README. Alternatively:

```bash
git clone https://github.com/Raymi666/XCDN-Bearing-Diagnosis.git
cd XCDN-Bearing-Diagnosis
```

Use a fresh **Python 3.10** environment. Tested on macOS (Apple silicon) using CPU inference. On macOS or Linux with Python 3.10 installed:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

On Windows (Command Prompt), use these two lines instead:

```bat
py -3.10 -m venv .venv
.venv\Scripts\activate.bat
```

Then, on either platform:

```bash
python -m pip install -r requirements.txt
python -m unittest -v
```

Expect **8 tests, OK**. The tests verify each checkpoint's SHA-256 and run both configurations on a synthetic input using each fold's weights. This is a software check, not a measurement of diagnostic performance.

### Reproduce the study with real recordings

1. Already have the Ottawa recordings? Use your existing ZIP or folder. Otherwise open [Huang and Baddour, Mendeley Data, version 1](https://data.mendeley.com/datasets/v43hmbwxpm/1) and click **Download All** (458 MB). This is the 36-record version, DOI 10.17632/v43hmbwxpm.1. The measurements are distributed separately by their authors under CC BY 4.0.
2. Put the data ZIP, named `v43hmbwxpm-1.zip`, in this folder. Do not extract it. Alternatively, replace the filename below with a quoted path to the ZIP or a folder containing the MAT files.
3. Run the following from the repository root:

```bash
python reproduce.py --raw v43hmbwxpm-1.zip
```

The program checks the 36 original files against [record_split.csv](record_split.csv), prepares `windows.npz`, and evaluates XCDN and Shared on the same four test folds. Expect **PASS: XCDN and Shared verified across 4 folds each for fault diagnosis and RPM regression.** This covers predicted class counts per recording, test accuracy, macro-F1, RPM regression R2 (absolute tolerance 0.000005) and both reference-fold masking counts. No probes, training or explanations run in this step.

The RPM-bin adversary is checked separately. In a fresh CPU installation, XCDN fold 1 returned 814 correct speed bins against 813 archived, out of 3,510. Two nearly tied speed-bin decisions across folds 1 and 2 changed between builds of PyTorch 2.10.0. Neither changed fault diagnosis. The verifier prints any differing hit count, and fails if it cannot be accounted for by near-ties between the true bin and its strongest rival (relative tolerance 0.00001, absolute 0.000001). Run `python reproduce.py --strict` to fail on **any** hit-count difference.

To replay from the existing cache, run `python reproduce.py` with no arguments. To rebuild without overwriting an existing cache, use `--raw v43hmbwxpm-1.zip --data new_windows.npz`. If a file is missing or a hash differs, check the dataset version, filenames and completeness of the download. Do not edit the expected hashes.

### Inspect the archived results without any installation

```bash
python demo.py
```

This standard-library example recomputes metrics from **archived prediction counts**, not from network inference. For confusion matrices and individual recordings, open [inspection.ipynb](inspection.ipynb) in Jupyter. In Colab, upload the notebook and the three CSV files it reads to the same runtime.

| Method | Mean macro-F1 | Sample SD | Errors / 14,040 |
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

## Preprocessing and conventional controls

After creating the cache above, run `python controls.py --fold 0` to fit the conventional classifiers. For preprocessing alone, use `python bearing_data.py v43hmbwxpm-1.zip` instead of the full replay on the first run.

The two inputs are resampled from 200 kHz to 10 kHz. Each 256-sample vibration window is resampled to 512 points before the FFT; the first 256 magnitudes after the frequency shift are retained. These are not the usual one-sided FFT bins. The RPM trace remains in the time domain. Class labels: 0 healthy, 1 inner race, 2 outer race.

The conventional controls fit scaling and 32-component PCA on development data only. The 384-feature check drops the first 128 vibration magnitudes while retaining all RPM samples.

### Evaluate one configuration and fold or refit the probes

From the same folder with `windows.npz` available, select a variant and fold. The original [checkpoints](checkpoints/) are loaded automatically. Each file is checked against [final_models.csv](final_models.csv) before tensor loading. The fold and architecture must match.

```bash
python evaluate.py --fold 0 --probes
python evaluate.py --variant Shared --fold 0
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

### Retrain one configuration (optional, compute-intensive)

```bash
python train.py --fold 0 --out runs/refit0.pth
python evaluate.py --fold 0 --refit --weights runs/refit0.pth
```

This is a reimplementation of the final fit with the selected hyperparameters, not the historical training script. It uses the 27 development recordings, Adam, batches of 64, fit seed 1041 and 120 joint epochs. It does not repeat the inner random search or guarantee identical weights. Use `--variant Shared` on both commands for the shared-code control. A new fit must be labelled as such.

## Scope and citation

The prediction counts, split identifiers and score tables are derived from the study runs. Fold 0 is the reference fold. In the tested environment, CPU replay from the raw recordings matched the archived fault predictions for XCDN, Shared and the conventional classifiers across all four folds. No new training results are included.

Software citation metadata: [CITATION.cff](CITATION.cff). Please cite the original measurements separately. The preceding [LATAM-SHM conference contribution](https://doi.org/10.58286/32435) is distinct from this manuscript and software.

**Private review draft.** No public release or redistribution license has been issued. For proposed changes, include the fold, variant, environment and a minimal test. Keep checkpoint-specific results separate from new experiments.
