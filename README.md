## About This Repository

This repository contains the code, selected data, and pretrained model weights
associated with the manuscript:

**“UAV Acoustic Source Localization Method and System Development Based on an
Optimized Microphone Array and CNN-SRP-PHAT.”**

The manuscript is currently unpublished. Publication details and citation
information will be updated when available.

The repository includes microphone array optimization, CNN-SRP-PHAT training
and evaluation, baseline comparisons, simulation experiments, and real-flight
error analysis. Third-party code and its applicable licenses are documented
in `THIRD_PARTY_NOTICES.md`.

[中文说明](README_zh.md) · [Experiment map](docs/EXPERIMENTS.md) · [Data and models](docs/DATA_AND_MODELS.md)

Research release curated on 2026-12-07 from the author's working project.
It contains core scripts, available trained weights, paired result tables,
RTK/acoustic records, and small data examples. The original working folders
and their Git staging area were not changed.

## Layout

```text
fpga_acoustic/
  simulation/                 corrected IcoCNN v4 + three four-method evaluations
    results_12_2/             archived paper results and figure/table generator
    results/best.pt           IcoCNN checkpoint (same file as results_12_2/best.pt)
    baseline/                 original paired traditional/CNN baseline rows
    datasets_hhxx/            original five mono source WAVs with train/val/test split
  record_wav/                 RTK labels, split, CNN training, ablation and evaluation
    examples_pair_features/   256/128/128 real feature samples for format/smoke checks
  realtime_srp_refactor/      FTDI capture and realtime processing dependencies
  rtk/                       synchronization analysis and real-flight error bars
  save_traj_results/          original flight RTK and localization CSVs
matlab/                      array optimization and frequency-weight sensitivity
data/                        synchronization logs and exact analysis-audio intervals
TDOA_Models_5_11_hhxx/        simulation CNN-TDOA reference model
LSTM_Models_5_11_hhxx/        historical acoustic classifier files
models/detector/             active CNN-MFCC detector and inference normalization
tools/                      preparation and release validation
docs/                       provenance, experiment mapping, scope and commands
```

## Install and check

Python 3.10+ is recommended. Install a PyTorch build appropriate for the target
CPU/CUDA environment, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
python tools/verify_release.py
python fpga_acoustic/simulation/train_ico_doa_baseline.py --verify-scenes-only
python fpga_acoustic/simulation/validate_ico_doa_pipeline.py
```

`einops` and `icoCNN` are vendored with their license notices. Optional backends
inside vendored einops (TensorFlow, JAX, Paddle, etc.) are not needed for PyTorch.
Hardware acquisition additionally uses `requirements-hardware.txt`, FTDI drivers,
and a configured FPGA/array. Raspberry Pi NTRIP forwarding requires `str2str`.

## Replot archived paper results (no retraining)

```bash
python tools/replot_paper.py
python fpga_acoustic/rtk/plot_real_flight_error_uncertainty.py --out reproduced/real_flight_uncertainty --block-seconds 10 --replicates 2000
```

For an editable Word table, run `python tools/replot_paper.py --table` after
installing python-docx. The archived CSVs retain their original delimiters;
some `.csv` files are tab separated. Readers should detect the delimiter.

## IcoCNN training and three evaluations

See [the exact commands](docs/EXPERIMENTS.md). Source WAV splits are strong_1/2/4
for training, strong_3 for validation, and held-out strong_5 for evaluation.
IcoCNN uses new angle-balanced synthetic scenes, not the exact original CNN
training scene sequence. It uses 32 channels and 496 microphone pairs.

The supplied checkpoint is the corrected 48 kHz v4 adapter, epoch 38. This is a
modified research baseline, not a byte-identical upstream icoDOA implementation.
Default paired evaluations reuse the three archived baseline methods and compute
IcoCNN on the matched source crops. Disable baseline reuse to recompute all four;
the supplied full CNN simulation path requires CUDA.

## Important scope distinctions

- Simulation CNN weights and real RTK-trained CNN weights are different files.
- Legacy script **D4** is the equal-size mixture, called **D3 in the manuscript**.
  Manuscript D4 is the full mixture/original full M6. See the explicit mapping.
- Mini feature examples are for API/format checks only. Full real-data retraining
  requires the omitted raw recordings or full feature shards.
- The original component-ablation M1–M6 checkpoints were not found in this local
  copy. Their evaluation results and training scripts are included; available
  data-ablation and sensitivity checkpoints are archived separately.
- Real-flight 3D reconstructions use RTK range and acoustic angles, not acoustic
  range estimation. Bootstrap intervals describe within-flight uncertainty.
- Audio-analysis snippets contain only the listed original intervals. The helper
  zero-pads unprovided intervals; the reconstructed WAV is not a full recording.

## GitHub upload

Use this folder as the repository root. Do not upload the surrounding working
project or its `.git` directory. Example commands for a **new empty repository**:

```bash
git init
git add .
git commit -m "Add acoustic localization research release"
git branch -M main
git remote add origin YOUR_REPOSITORY_URL
git push -u origin main
```

If updating an existing repository, copy these files into a separate clone and
review the changes there. Do not force-push. No repository was initialized or
published by the packaging process.

## Attribution and licensing

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Upstream icoDOA/icoCNN GPL
license texts and the einops license are retained. No new permissive license has
been assigned to the author's original code, data, or model weights in this
packaging step. A public repository alone does not specify their reuse terms.
