# InSAR Fissure Detection - Random Forest

A Random Forest classifier to detect ground fissures/surface openings from InSAR interferograms (wrapped/unwrapped phase + coherence), evaluated per-satellite with leave-one-group-out cross-validation and blind tests on held-out interferograms. It also includes a robustness analysis that injects synthetic phase-unwrapping errors to measure how detection performance degrades under localized phase jumps.

> This repository contains code only. The InSAR dataset is not distributed here.

## Pipeline overview

Entry point: [`main.py`](main.py). For each satellite group defined in `SAT_GROUPS`:

1. Load and filter the dataset, extract fixed-size tiles around candidate pixels (central + context window).
2. Build a balanced training set and a blind test set (held out by acquisition date).
3. Train a Random Forest with leave-one-group-out CV (`utils/train_cv.py`).
4. Reconstruct predictions back into a georeferenced raster, compute spatial metrics (IoU, detection rate, false-alarm rate) against ground-truth fissures, and plot results.
5. Aggregate results across all blind tests and satellites (ROC curves, feature importance, summary tables).

A module-level flag, `RUN_ROBUSTNESS` (top of the script), toggles an additional step appended to each blind test:

- **`RUN_ROBUSTNESS = False`** - standard pipeline only (steps 1-5 above).
- **`RUN_ROBUSTNESS = True`** - additionally applies a constant phase jump to the entire blind-test map at increasing amplitudes (`utils/perturbation.py`, `utils/robustness_analysis.py`), runs inference on the same tiles (a fixed fraction, `ROBUSTNESS_FRACTION`, default 1.0 = full coverage) with the trained CV models, and plots the resulting degradation curve (IoU / detection rate vs. jump amplitude).

## Module map (`utils/`)

| Module | Role |
|---|---|
| `dataset_adapter.py` | Load InSAR interferograms from a cropped `.npy` archive, with satellite/date/pass/resolution filtering |
| `dataset.py` | Extract tiles from interferograms and build balanced/full training datasets |
| `preprocess.py` | Filter metadata to avoid data leakage across splits; extract per-tile features (statistical, directional, texture, phase-specific) |
| `train_cv.py` | Random Forest training with leave-one-group-out cross-validation |
| `postprocess.py` | Feature importance ranking; spatial validation against ground-truth fissures (IoU, Hausdorff distance, detection/false-alarm rates) |
| `metrics.py` | Aggregates CV and spatial metrics across blind tests and satellites; exports summary tables |
| `perturbation.py` | Applies a uniform synthetic phase jump to the full unwrapped map and draws a random tile subsample, for robustness testing |
| `robustness_analysis.py` | Orchestrates the perturbation sweep and plots dose-response curves |
| `tiff.py` | Reconstruct georeferenced raster predictions from tile-level outputs |
| `custom_plot.py` | All figure generation (CV metrics, InSAR/inference maps, IoU overlays, cross-satellite comparisons) |
| `logger.py`, `save_and_load.py` | Console/file logging; pickle helpers |

## Setup

```bash
pip install -r requirements.txt
```

Requires Python 3.9+.

## Usage

Set `data_path` at the top of `main.py` to your dataset file, choose `RUN_ROBUSTNESS`, then run:

```bash
python main.py
```

Outputs (per-satellite metrics, figures, rasters, summary CSVs/JSON) are written to `Output/RF_{TILE_SIZE}_{TILE_CENTRAL}_ratio{RATIO}_robustness{RUN_ROBUSTNESS}_jump{ROBUSTNESS_JUMP_LAMBDAS}_fraction{ROBUSTNESS_FRACTION}/`.

## Data format

The pipeline expects a list of dicts (one per interferogram), each with (at minimum): `unwrapped`, `wrapped`, `coh`, `mask` (2D float32 arrays), plus metadata (`satellite`, `date`, `orbit_pass`, `crs`, `bounding_box`, `pixel_size`, `lambda`, `detrend`, ground-truth fissure geometries). See `utils/dataset_adapter.py` for the exact schema.
