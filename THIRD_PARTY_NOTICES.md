# Third-party components

- `fpga_acoustic/simulation/icoCNN/`: David Diaz-Guerra's icosahedral CNN layers.
  Retained notice: `fpga_acoustic/simulation/icoCNN_LICENSE` (GPL text).
- `acousticTrackingModels.py` and `acousticTrackingModules.py`: upstream icoDOA
  components, retained with `icoDOA_LICENSE`. The local adapter implements changes
  described in `ico_doa_baseline.py` and `docs/DATA_AND_MODELS.md`.
- `fpga_acoustic/simulation/einops/`: vendored einops, with `einops_LICENSE`.
  Unused upstream tests were omitted; source/backend notices were retained.

These third-party licenses apply to their respective components. The packaging
step does not replace them or assign a new license to the author's original
research scripts, data, or checkpoints. Review and choose the intended reuse
terms for original materials before advertising a license for the repository.
