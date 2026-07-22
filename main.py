import sys
import numpy as np
import pandas as pd
from datetime import datetime
start_time = datetime.now()

# Custom imports
from utils.dataset_adapter import InSARDataLoader
from utils.preprocess import filter_data
from utils.dataset import extract_tiles, dataset_creation
from utils.preprocess import prepare_for_cv
from utils.train_cv import train_RF_cv
from utils.custom_plot import (plot_cv_results, create_visualization_from_pipeline,
    create_insar_visualization,
    find_interferogram_in_results, visualize_iou, comparative_sat)
from utils.logger import init_logger
from utils.postprocess import top_features
from utils.tiff import reconstruct_raster_from_tiles, compute_global_extent
from utils.postprocess import calculate_spatial_metrics_fissures
from utils.metrics import MetricsCollector
from utils.robustness_analysis import run_robustness_analysis, plot_robustness_curve

# =====================================================================
# CONFIG
# =====================================================================
data_path = "dataset.npy"
TILE_SIZE = 27
TILE_CENTRAL = 9
RATIO = 2

# --- Robustness config ---
RUN_ROBUSTNESS = True          # active l'analyse de robustesse aux erreurs de unwrapping
ROBUSTNESS_JUMP_LAMBDAS = (0.0, 0.25, 0.5, 1.0)   # amplitudes de saut (SEUL paramètre qui varie)
ROBUSTNESS_FRACTION = 0.3      # fraction FIXE de tuiles perturbées (constante à tous les niveaux)
ROBUSTNESS_SELECTION = 'clusters'  # 'clusters' (zones contiguës) ou 'random' (dispersé)
ROBUSTNESS_N_CLUSTERS = 2      # nombre de zones d'erreur contiguës (mode 'clusters' seulement)

# =====================================================================
# LOAD DATASET
# =====================================================================
loader = InSARDataLoader(data_path, seed=42, verbose=1)
results, meta = loader.load()

metrics_collector = MetricsCollector()
global_extent = compute_global_extent(results)

# =====================================================================
# SATELLITE GROUPS
# =====================================================================
SAT_GROUPS = {
    "ALOS2":   ["ALOS2"],
    "ASAR":    ["ASAR"],
    "RS1":     ["RS1"],
    "RS2":     ["RS2"],
    "S1":      ["S1"],
    "CSK":     ["CSK"],
    "TSX_PAZ": ["TSX", "PAZ"],  # Fused: same X-band, similar geometries
}

list_satellites = list(SAT_GROUPS.keys())

for sat, sat_list in SAT_GROUPS.items():
    output_dir = f"Output/RF_{TILE_SIZE}_{TILE_CENTRAL}_ratio{RATIO}"

    if hasattr(sys.stdout, 'close') and sys.stdout != sys.__stdout__:
        sys.stdout.close()
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__
    init_logger(logs_dir=f"{output_dir}/{sat}", comment=None)

    # Retrieve idx for current satellite group
    idx = meta[meta['satellite'].isin(sat_list)].index.tolist()
    print(f"{'#'*60}")
    print(f"Satellite: {sat} ({' + '.join(sat_list)}, {len(idx)} samples)")
    print(f"{'#'*60}")
    
    if len(idx) == 0:
        print(f"  → No samples for {sat}, skipping")
        continue

    # Filter data to avoid splitting bias
    idx_filter = filter_data(
        meta,
        idx,
        levels=[['image_group']],
        display_cols=['satellite', 'date', 'pass', 'resolution', 'image_group', 'detrend'],
        verbose=0
    )

    # Extract tiles
    tiles = extract_tiles(
        results,
        meta,
        idx_filter,
        tile_size=TILE_SIZE,
        tile_central=TILE_CENTRAL,
        verbose=0
    )

    # Create training dataset
    ds_all, ds_balanced = dataset_creation(
        tiles,
        save_plot=False,
        verbose=0,
        out_dir=f"{output_dir}/dataset/{sat}",
        version='balanced',
        ratio=RATIO
    )

    if len(ds_all) == 0:
        print("  → No valid tiles, skipping")
        continue

    # Process each blind test (by date)
    list_blind_test = ds_all['date'].unique()
    for idx_blind_test in list_blind_test:
        ds_blind_group = ds_all[ds_all['date'] == idx_blind_test]
        random_image_idx = ds_blind_group['image_idx'].sample(n=1, random_state=42).iloc[0]
        ds_all_test = ds_blind_group[ds_blind_group['image_idx'] == random_image_idx]
        ds_balanced_train = ds_balanced[ds_balanced['date'] != idx_blind_test]
        nom_interferogram_blind_test = str(ds_all_test['interferogram'].unique()[0])
        print(f"Processing blind test of {nom_interferogram_blind_test}")

        if len(ds_balanced_train) == 0:
            print("  → No training data for this blind test, skipping")
            continue

        # Prepare data for CV
        ds_cv = prepare_for_cv(ds_balanced_train, verbose=0)
        ds_blind = prepare_for_cv(ds_all_test, verbose=0)

        # Train RF with nested CV
        results_cv = train_RF_cv(
            ds_cv,
            ds_blind,
            n_estimators=100,
            max_depth=10,
            random_state=42,
            verbose=1
        )

        # Plot CV metrics
        results_plot = plot_cv_results(
            results_cv,
            save_path=f"{output_dir}/{sat}",
            file_name=f"{nom_interferogram_blind_test}_metrics.pdf",
            verbose=0
        )

        # Feature importance
        results_feature = top_features(results_cv, n_top=-1, verbose=0)

        # Save pickle
        from utils.save_and_load import save_with_pickle
        save_with_pickle(
            data={'results_plot': results_plot, 'results_feature': results_feature},
            filename=f"{output_dir}/{sat}/{nom_interferogram_blind_test}.pkl"
        )

        # Reconstruct inference
        output_tiff_path = f"{output_dir}/{sat}/{nom_interferogram_blind_test}_yBlind.tiff"
        reconstruction_info = reconstruct_raster_from_tiles(
            ds_test=ds_all_test,
            y_predictions=results_cv['y_blind'],
            output_path=output_tiff_path,
            tile_central_size=TILE_CENTRAL,
            nodata_value=255
        )

        # Plot inference + InSAR + Fissures
        output_viz_path = f"{output_dir}/{sat}/{nom_interferogram_blind_test}_inference.pdf"
        create_visualization_from_pipeline(
            results=results,
            interferogram_name=nom_interferogram_blind_test,
            prediction_path=output_tiff_path,
            output_path=output_viz_path,
            is_wrapped=True,
            fixed_extent=global_extent,
            zoom_factor=1.0
        )

        # Spatial metrics
        insar_data_dict = find_interferogram_in_results(results, nom_interferogram_blind_test)
        spatial_inference_results = calculate_spatial_metrics_fissures(
            fissures=insar_data_dict['fissures'],
            prediction_path=output_tiff_path,
            insar_meta=insar_data_dict['meta'],
            buffer_distance=30,
            prediction_threshold=None
        )

        # IoU visualization
        output_iou_path = f"{output_dir}/{sat}/{nom_interferogram_blind_test}_iou.png"
        visualize_iou(
            iou_results=spatial_inference_results,
            prediction_path=output_tiff_path,
            output_path=output_iou_path
        )

        # ===================================================================
        # ROBUSTNESS ANALYSIS: Phase Unwrapping Errors (réponse reviewer)
        # ===================================================================
        # Perturbe UNIQUEMENT les tuiles unwrapped du blind test avec des sauts
        # de phase localisés (λ/4, λ/2, λ), réutilise les modèles CV, et mesure
        # la dégradation des métriques spatiales (IoU, detection rate).
        if RUN_ROBUSTNESS:
            df_robustness = run_robustness_analysis(
                ds_blind=ds_blind,
                results_cv=results_cv,
                ds_all_test=ds_all_test,
                insar_data_dict=insar_data_dict,
                reconstruct_fn=reconstruct_raster_from_tiles,
                spatial_metrics_fn=calculate_spatial_metrics_fissures,
                output_tiff_base=f"{output_dir}/{sat}/{nom_interferogram_blind_test}",
                tile_central_size=TILE_CENTRAL,
                jump_lambdas=ROBUSTNESS_JUMP_LAMBDAS,
                fraction=ROBUSTNESS_FRACTION,
                selection_mode=ROBUSTNESS_SELECTION,
                n_clusters=ROBUSTNESS_N_CLUSTERS,
                buffer_distance=30,
                viz_fn=create_insar_visualization,
                viz_output_base=f"{output_dir}/{sat}/{nom_interferogram_blind_test}",
                viz_is_wrapped=True,
                viz_fixed_extent=global_extent,
                viz_zoom_factor=1.0,
                random_state=42,
                verbose=1,
            )

            if len(df_robustness) > 0:
                # Sauvegarder le CSV
                robustness_csv = f"{output_dir}/{sat}/{nom_interferogram_blind_test}_robustness.csv"
                df_robustness.to_csv(robustness_csv, index=False)

                # Tracer la courbe dose-réponse
                robustness_pdf = f"{output_dir}/{sat}/{nom_interferogram_blind_test}_robustness.pdf"
                plot_robustness_curve(
                    df_robustness,
                    output_path=robustness_pdf,
                    satellite=sat,
                    interferogram=nom_interferogram_blind_test,
                    verbose=1,
                )

        # Collect metrics
        metrics_collector.add_blind_test_results(
            satellite=sat,
            interferogram_name=nom_interferogram_blind_test,
            results_cv=results_cv,
            results_feature=results_feature,
            results_plot=results_plot,
            spatial_results=spatial_inference_results
        )

        # Print blind test summary
        bt_stats = metrics_collector.compute_blind_test_statistics(sat, nom_interferogram_blind_test)
        print(f"\n=== Blind Test: {nom_interferogram_blind_test} ===")
        print(f"N folds: {bt_stats['n_folds']}")
        for metric_name, metric_data in bt_stats['metrics'].items():
            print(f"  {metric_name}: {metric_data['mean']:.4f} ± {metric_data['std']:.4f}")
        
        spatial = bt_stats['spatial']
        print(f"\n--- Spatial Metrics ---")
        print(f"  IoU: {spatial['iou']:.4f}")
        print(f"  Detection rate: {spatial['detection_rate']:.2%}")
        print(f"  Mean distance: {spatial['mean_dist_pred_to_fissure']:.1f}m")
        print(f"  False alarm rate: {spatial['false_alarm_rate_per_km2']:.1f} px/km²\n")

    # Satellite summary
    print(f"\n{'='*60}")
    print(f"Summary: {sat}")
    print(f"{'='*60}\n")

    sat_stats = metrics_collector.compute_satellite_statistics(sat)
    print("Global Statistics:")
    for metric_name, metric_data in sat_stats.items():
        mean = metric_data['mean']
        std = metric_data['std']
        min_val = metric_data['min']
        max_val = metric_data['max']
        if metric_name.startswith('spatial_'):
            n = metric_data['n_tests']
            display_name = metric_name.replace('spatial_', '').upper()
            print(
                f"  {display_name}: {mean:.4f} ± {std:.4f} "
                f"(min={min_val:.4f}, max={max_val:.4f}, n={n})"
            )
        else:
            n = metric_data['n_folds']
            print(
                f"  {metric_name.upper()}: {mean:.4f} ± {std:.4f} "
                f"(min={min_val:.4f}, max={max_val:.4f}, n={n})"
            )

    # Plot curves
    metrics_collector.plot_global_roc_curve(
        satellite=sat,
        output_path=f"{output_dir}/{sat}/global_roc_curve.pdf"
    )
    metrics_collector.plot_feature_importance(
        satellite=sat,
        top_n=20,
        output_path=f"{output_dir}/{sat}/global_feature_importance.pdf"
    )
    metrics_collector.plot_spatial_metrics_comparison(
        output_path=f"{output_dir}/{sat}/spatial_metrics_comparison.pdf"
    )

# =====================================================================
# FINAL SUMMARY (ALL SATELLITES)
# =====================================================================
print(f"\n{'='*60}")
print(f"FINAL SUMMARY")
print(f"{'='*60}\n")

metrics_collector.export_summary_table(
    output_path=f"{output_dir}/summary_all_satellites.csv"
)
metrics_collector.export_detailed_results(
    output_path=f"{output_dir}/detailed_results.json"
)
comparative_sat(
    metrics_collector,
    list_satellites,
    output_path=f"{output_dir}/comparison_all_satellites.pdf"
)
metrics_collector.export_feature_importance_table(
    top_n=0,
    output_path=f"{output_dir}/all_features_importance.csv"
)
metrics_collector.plot_spatial_metrics_comparison(
    output_path=f"{output_dir}/spatial_metrics_comparison.pdf"
)
metrics_collector.export_spatial_metrics_compact(
    output_path=f"{output_dir}/spatial_metrics_compact.csv"
)

end_time = datetime.now()
elapsed_time = end_time - start_time

print(f"\n{'='*60}")
print(f"ALL RESULTS SAVED")
print(f"{'='*60}")
print(f"Output: {output_dir}")
print(f"Time: {elapsed_time}")
print(f"{'='*60}")