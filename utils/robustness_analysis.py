"""
Robustness Analysis for Phase Unwrapping Errors
================================================

Orchestrates the robustness analysis pipeline.

Principle:
  1. A CONSTANT phase jump (λ/2 or λ, converted to cm using this
     interferogram's actual radar wavelength) is applied to the ENTIRE
     unwrapped map of the blind test (global perturbation, not localized
     by tile) - simulates a real unwrapping error affecting an entire zone.
  2. A FIXED sub-sample of tiles (e.g., 30%) is drawn once and reused
     across all intensity levels, so spatial comparison remains consistent
     from one level to the next.
  3. Normal CV has already trained N models (one per fold) - we REUSE them
     (no retraining).
  4. For each level, we re-extract features on the perturbed sub-sample,
     predict with each CV model, reconstruct a raster (out-of-sample tiles
     remain nodata), and calculate spatial metrics (IoU, detection rate).
  5. We plot the dose-response curve: performance vs perturbation amplitude.

This file provides:
  - run_robustness_analysis()  : main function
  - plot_robustness_curve()    : dose-response visualization
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils.perturbation import (
    perturb_full_map, select_random_subset, subset_ds, valid_tile_mask,
    make_perturbation_levels, phase_jump_to_cm,
)
from utils.train_cv import select_input_features


def run_robustness_analysis(
    ds_blind,
    results_cv,
    ds_all_test,
    insar_data_dict,
    reconstruct_fn,
    spatial_metrics_fn,
    output_tiff_base,
    wavelength_m,
    tile_central_size=9,
    jump_lambdas=(0.5, 1.0),
    fraction=1.0,
    buffer_distance=30,
    random_state=42,
    verbose=1,
    viz_fn=None,
    viz_fixed_extent=None,
    viz_zoom_factor=1.0,
):
    """
    Evaluates SPATIAL robustness of the model to a global unwrapping error.

    Args:
        ds_blind: dict from prepare_for_cv (blind test tiles)
        results_cv: result from train_RF_cv (contains 'models')
        ds_all_test: DataFrame of blind test tiles (for reconstruction),
            same row order as ds_blind
        insar_data_dict: dict with 'wrapped', 'unwrapped', 'coh', 'fissures',
            'meta' (from find_interferogram_in_results)
        reconstruct_fn: function reconstruct_raster_from_tiles
        spatial_metrics_fn: function calculate_spatial_metrics_fissures
        output_tiff_base: prefix path for output tiffs
        wavelength_m: radar wavelength (full lambda) in meters for this
            satellite - an authoritative value from the caller (the
            dataset's own per-tile metadata can be unreliable), used to
            convert the jump_lambdas into a physically correct displacement
        tile_central_size: central tile size
        jump_lambdas: jump amplitudes (in lambda) applied to the ENTIRE
            map - 0.5 = λ/2 (Medium), 1.0 = λ (Strong). The clean level
            (0.0) is not included: inference without perturbation is already
            produced by the normal pipeline.
        fraction: FIXED fraction of tiles sampled for inference
            (identical across all levels, to compare the same tiles;
            1.0 = full coverage, no gaps in the reconstructed raster)
        buffer_distance: buffer for spatial metrics (m)
        random_state: seed (fixes the tile sub-sample)
        verbose: verbosity
        viz_fn: function create_insar_visualization (optional). If provided,
            generates 3 visualizations per level (wrapped / unwrapped / coh),
            each with its own colorbar scale (same template as normal
            inference: satellite background + InSAR + prediction).
        viz_fixed_extent: fixed extent (xmin, xmax, ymin, ymax) for viz_fn
        viz_zoom_factor: zoom/margin factor for viz_fn

    Returns:
        DataFrame with one row per perturbation level:
            [level, name, jump_lambda, jump_cm, wavelength_m, fraction,
             iou, detection_rate, mean_dist, false_alarm_rate]
    """
    models = results_cv.get('models', [])
    if len(models) == 0:
        print("    [SKIP robustness] No model trained in results_cv")
        return pd.DataFrame()

    if wavelength_m is None or (isinstance(wavelength_m, float) and np.isnan(wavelength_m)):
        print("    [SKIP robustness] No wavelength provided for this satellite - "
              "cannot convert the jump to a physically meaningful displacement")
        return pd.DataFrame()

    levels = make_perturbation_levels(jump_lambdas=jump_lambdas, fraction=fraction)

    if verbose >= 1:
        print(f"    Wavelength for this interferogram: {wavelength_m*100:.2f} cm "
              f"(lambda = {wavelength_m:.4f} m)")

    # Drop tiles outside the actual InSAR footprint (NaN in any layer) before
    # sampling/inference - these come from outside the study zone and should
    # not be predicted on or plotted.
    valid_mask = valid_tile_mask(ds_blind)
    n_invalid = int((~valid_mask).sum())
    if n_invalid > 0:
        if verbose >= 1:
            print(f"    Excluding {n_invalid} tile(s) outside the study zone (NaN)")
        ds_blind = subset_ds(ds_blind, valid_mask)
        ds_all_test = ds_all_test.iloc[valid_mask].reset_index(drop=True)

    # Sub-sample of tiles drawn ONCE, reused across all levels
    n_tiles = ds_blind['X_unwrapped_central'].shape[0]
    subset_mask = select_random_subset(n_tiles, fraction=fraction, random_state=random_state)
    ds_all_test_subset = ds_all_test.iloc[subset_mask].reset_index(drop=True)

    if verbose >= 1:
        print(f"\n{'='*60}")
        print(f"ROBUSTNESS ANALYSIS - Phase Unwrapping Errors (global map perturbation)")
        print(f"{'='*60}")
        print(f"{len(levels)} levels | {len(models)} reused CV models | "
              f"{int(subset_mask.sum())}/{n_tiles} tiles sampled ({fraction:.0%})")

    rows = []

    for lv in levels:
        # 1. Perturb the ENTIRE unwrapped map (constant, uniform jump, scaled
        #    to this satellite's actual wavelength)
        if lv['jump_lambda'] == 0.0:
            ds_pert = ds_blind
        else:
            ds_pert = perturb_full_map(
                ds_blind, jump_lambda=lv['jump_lambda'], wavelength_m=wavelength_m
            )

        # 2. Restrict to fixed tile sub-sample
        ds_pert_subset = subset_ds(ds_pert, subset_mask)

        # 3. Re-extract features on the perturbed sub-sample
        X_subset, _ = select_input_features(ds_pert_subset, verbose=0)

        # 4. Predict with each CV model
        # IMPORTANT: reconstruct_raster_from_tiles expects a LIST of arrays
        # (one per fold) that it sums internally via np.sum(axis=0).
        y_blind_list = [np.atleast_1d(rf.predict(X_subset)) for rf in models]

        # 5. Reconstruct raster on sub-sample only
        #    (out-of-sample tiles remain nodata)
        out_tiff = f"{output_tiff_base}_pert_{lv['name']}.tiff"
        reconstruct_fn(
            ds_test=ds_all_test_subset,
            y_predictions=y_blind_list,
            output_path=out_tiff,
            tile_central_size=tile_central_size,
            nodata_value=255,
        )

        jump_cm = phase_jump_to_cm(lv['jump_lambda'], wavelength_m) if lv['jump_lambda'] > 0 else 0.0

        # 6. Visualizations (wrapped / unwrapped / coh) - same template as
        #    normal inference, each layer with its own color scale.
        #    For the UNWRAPPED map we display the DISTURBED map (clean + the
        #    same constant jump added to the tiles), so the colorbar shows the
        #    amplitude shift. Wrapped and coherence stay clean, since the
        #    unwrapping error only affects the unwrapped product.
        if viz_fn is not None:
            insar_pert = dict(insar_data_dict)
            insar_pert['unwrapped'] = insar_data_dict['unwrapped'] + jump_cm
            for is_wrapped, suffix in ((True, 'wrapped'), (False, 'unwrapped'), ('coh', 'coh')):
                viz_input = insar_pert if is_wrapped is False else insar_data_dict
                viz_fn(
                    insar_data_dict=viz_input,
                    prediction_path=out_tiff,
                    output_path=f"{output_tiff_base}_pert_{lv['name']}_{suffix}.pdf",
                    is_wrapped=is_wrapped,
                    fixed_extent=viz_fixed_extent,
                    zoom_factor=viz_zoom_factor,
                )

        # 7. Spatial metrics
        spatial = spatial_metrics_fn(
            fissures=insar_data_dict['fissures'],
            prediction_path=out_tiff,
            insar_meta=insar_data_dict['meta'],
            buffer_distance=buffer_distance,
            prediction_threshold=None,
        )

        row = {
            'level': lv['level'],
            'name': lv['name'],
            'label': lv['label'],
            'jump_lambda': lv['jump_lambda'],
            'jump_cm': jump_cm,
            'wavelength_m': wavelength_m,
            'fraction': fraction,
            'n_sampled': int(subset_mask.sum()),
            'iou': spatial.get('iou', np.nan),
            'detection_rate': spatial.get('detection_rate', np.nan),
            'mean_dist': spatial.get('mean_dist_pred_to_fissure', np.nan),
            'false_alarm_rate': spatial.get('false_alarm_rate_per_km2', np.nan),
        }
        rows.append(row)

        if verbose >= 1:
            print(f"  {lv['label']:35s} (+{jump_cm:.2f} cm) → IoU={row['iou']:.4f}, "
                  f"DetRate={row['detection_rate']:.2%}")

    df_robustness = pd.DataFrame(rows)

    return df_robustness


def plot_robustness_curve(df_robustness, output_path, satellite='', interferogram='',
                          verbose=1):
    """
    Plots the dose-response curve: performance vs perturbation amplitude.

    Args:
        df_robustness: DataFrame from run_robustness_analysis
        output_path: output PDF path
        satellite: satellite name (title)
        interferogram: interferogram name (title)
        verbose: verbosity
    """
    if len(df_robustness) == 0:
        return

    fig, ax = plt.subplots(1, 1, figsize=(7, 5))

    x = df_robustness['jump_lambda'].values
    x_labels = df_robustness['name'].values
    x_cm = df_robustness['jump_cm'].values if 'jump_cm' in df_robustness.columns else None

    ax.plot(x, df_robustness['iou'], 'o-', linewidth=2, markersize=9,
            color='#0047AB', label='IoU')
    ax.plot(x, df_robustness['detection_rate'], 's-', linewidth=2, markersize=9,
            color='#DC143C', label='Detection rate')
    ax.set_xlabel('Phase jump amplitude (fraction of $\\lambda$)', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Classification performance vs unwrapping error', fontsize=12)
    ax.set_xticks(x)
    if x_cm is not None:
        ax.set_xticklabels(
            [f'{xl}\n({xv:.2f}$\\lambda$, {xc:.1f}cm)' for xl, xv, xc in zip(x_labels, x, x_cm)],
            fontsize=9)
    else:
        ax.set_xticklabels([f'{xl}\n({xv:.2f}$\\lambda$)' for xl, xv in zip(x_labels, x)],
                           fontsize=9)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.02)

    title = 'Robustness to Phase Unwrapping Errors'
    if satellite:
        title += f' - {satellite}'
    if interferogram:
        title += f'\n{interferogram}'
    fig.suptitle(title, fontsize=13, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    if verbose >= 1:
        print(f"    Robustness curve: {output_path}")