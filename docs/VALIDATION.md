# Release checks (2026-12-07)

The release was checked locally using the available Python `acoustic` environment.
These checks validate packaging and selected workflows; they are not new paper experiments.

Passed checks:

- Parse every supplied Python file; check expected licenses and release assets.
- Verify the four-method azimuth and SNR summary keys, source/model aliases and audio intervals.
- CPU forward passes through both the real RTK CNN and the simulation CNN checkpoints.
- Load the published epoch-38 IcoCNN checkpoint with the corrected v4 feature profile.
- Load the active CNN-MFCC detector using the reduced normalization archive.
- Verify source-WAV separation and scene counts: train 1728, validation 99, fixed validation 50.
- Run the IcoCNN known-angle pipeline test (waveform consistency, steering geometry and upper output).
- Complete one-repeat **IcoCNN-only** smoke runs of all three evaluation entry points.
  The azimuth/SNR smoke runs use one condition each; complex smoke covers the 11 conditions.
- Replot both archived four-method figures into an independent output directory.
- Recompute real-flight 10-second block-bootstrap MAE intervals (2000 resamples), matching
  archived real-flight summary values to the displayed precision.
- Recompute the 217-probe synchronization/RTK interpolation analysis from the curated CSVs.
- Reconstruct the explicit analysis-audio windows and reproduce band energy/SNR statistics.

Not rerun during packaging:

- Full 200-repeat four-method CUDA experiments or full training.
- MATLAB optimization/plotting (scripts and their required data/notes are provided).
- FTDI FPGA acquisition, actual Raspberry Pi serial/NTRIP communication or new flights.
- Original component-ablation M1–M6 checkpoint inference: those six checkpoints were not found locally.

Temporary verification outputs are kept outside the release folder. No smoke-test
weights or metrics replace the archived paper checkpoints/results.
