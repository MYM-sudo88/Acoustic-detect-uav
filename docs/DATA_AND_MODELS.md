# Data, model roles and reproducibility scope

## Model register

| Asset | Role | Important distinction |
|---|---|---|
| `TDOA_Models_5_11_hhxx/tdoa_cnn.pt` and matching norm | Original synthetic-simulation CNN reference | Same bytes as the copy inside `fpga_acoustic/simulation/`; not an M6 ablation checkpoint |
| `simulation/results/best.pt` | Corrected IcoCNN v4 | Epoch 38; 32 channels, 496 pairs; same bytes as `results_12_2/best.pt` |
| `models_cnn-srp-phat` and `record_wav/real_rtk_absolute_fixed_split_6_8_2` | Available real RTK-trained CNN inference model | Retained in original runtime-compatible locations; not silently relabeled as an original component-ablation checkpoint |
| `record_wav/fixed_flight_ablation_m6` | Available fixed-only / flight-only / equal-size mixture models | Legacy D4 here means manuscript D3 |
| `record_wav/hyperparam_sensitivity_m6` | Six available sensitivity variants | PHAT spacing, soft-label width and regression weight |
| `models/detector` | CNN-MFCC UAV detector | Includes exact normalization inference fields; original detector training arrays are omitted |
| `LSTM_Models_5_11_hhxx` | Historical classifier artifact | Not the CNN-SRP-PHAT delay model |

The `real_rtk_ablation_M1_M6` checkpoint directory referenced by the original
component-ablation report is absent from this local workspace. No substitute
weights have been assigned to those six paper rows. Their training/evaluation
code, per-window predictions and summary tables are included.

## Provided raw/core data

- Five original mono WAVs: strong_1/2/4 training sources, strong_3 validation,
  strong_5 held-out evaluation. Each keeps its original bytes and name.
- The paper's paired traditional/CNN baseline trial rows and four-method
  `results_12_2` results. These are archived outputs, not independent test sets.
- Real-flight RTK and raw acoustic-angle CSVs, including flights 6_9_5 and 6_9_6.
- Software synchronization probes, RTK, audio timing, frame timing, gimbal CSVs,
  stationary camera/microphone RTK positions and only the needed session fields.
- Exact 32-channel PCM16 intervals from hhxx_4.wav: 0.5–2.5 s, 3.5–4.5 s,
  and 20–25 s. Original sample positions are recorded in `parts.json`.
- Real pair-feature mini examples: 256 train, 128 validation, 128 test, sampled
  deterministically from the first shard in each original split. Original source
  shard names and row indices are recorded in `subset_provenance.json`.

## Intentionally omitted

Full 32-channel recording sessions, native videos, large precomputed NPZ caches,
temporary conversion environments, old transfer ZIPs, superseded baselines,
personal credentials and raw device/process logs are omitted.

The source split manifests and full dataset metadata are retained for traceability.
They still describe the **full original dataset**; their file lists do not imply
that every recording or shard is present in this minimal release. Paths inside
historical reports can describe the original workstation and are not runtime
configuration. Rebuild the full data tree before full real-data retraining.

## Parameter audit: preserve actual configurations

- Simulation/icoDOA front end: 48 kHz waveform synthesis, 16 kHz localization,
  0.8-second windows, nominal 500–1949 Hz processing band, 32 channels/496 pairs.
- The archived real RTK dataset metadata records 80–6000 Hz features, 11 PHAT
  exponents, 97 delay positions, 160 candidate pairs and 64 pairs per window.
  These metadata values were not rewritten to force agreement with simulation.
- The deployed array's radial positions are 0.142914, 0.285819, 0.371985 and
  0.459226 meters. MATLAB design results use the recorded optimization geometry;
  do not assume all historical geometric configurations are numerically identical.
- IcoCNN v4 uses normalized steering directions and an upper-hemisphere output.
  Its angle-balanced training scenes differ from the original CNN scene sequence,
  even though the source-WAV split and held-out evaluation audio are shared.

This release preserves those distinctions instead of silently changing scientific
settings during file organization. Exact agreement of a new run also depends on
the checkpoint, seed, preprocessing, source crops and CPU/CUDA numerical behavior.

## Provenance

`source_files.json` lists copied source files with their original hashes.
`portability_changes.json` lists path adaptations made in release copies.
`file_manifest.json` records final release file hashes and sizes.
`dataset_group_mapping.json` maps manuscript and legacy group names.
Run `python tools/verify_release.py` after download to check integrity.
