"""
Robustness Analysis for Phase Unwrapping Errors
================================================

Orchestration de l'analyse de robustesse pour répondre au reviewer.

Principe:
  1. Le CV normal a déjà entraîné N modèles (un par fold) — on les RÉUTILISE
  2. Pour chaque niveau de perturbation, on:
     - perturbe les tuiles unwrapped du blind test
     - ré-extrait les features
     - prédit avec chaque modèle du CV
     - calcule les métriques spatiales (IoU, detection rate) sur la reconstruction
  3. On trace la courbe dose-réponse: performance vs amplitude de perturbation

Ce fichier fournit:
  - run_robustness_analysis()  : la fonction principale
  - plot_robustness_curve()    : visualisation dose-réponse
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from utils.perturbation import (perturb_ds_blind, make_perturbation_levels,
                                extract_tile_positions)
from utils.train_cv import select_input_features


def run_robustness_analysis(
    ds_blind,
    results_cv,
    ds_all_test,
    insar_data_dict,
    reconstruct_fn,
    spatial_metrics_fn,
    output_tiff_base,
    tile_central_size=9,
    jump_lambdas=(0.0, 0.25, 0.5, 1.0),
    fraction=0.3,
    selection_mode='clusters',
    n_clusters=2,
    buffer_distance=30,
    viz_fn=None,
    viz_output_base=None,
    viz_is_wrapped=True,
    viz_fixed_extent=None,
    viz_zoom_factor=1.0,
    random_state=42,
    verbose=1,
):
    """
    Évalue la robustesse du modèle aux erreurs de phase unwrapping.

    Args:
        ds_blind: dict de prepare_for_cv (tuiles du blind test)
        results_cv: résultat de train_RF_cv (contient 'models')
        ds_all_test: DataFrame des tuiles du blind test (pour reconstruction)
        insar_data_dict: dict avec 'fissures', 'meta' (de find_interferogram_in_results)
        reconstruct_fn: fonction reconstruct_raster_from_tiles
        spatial_metrics_fn: fonction calculate_spatial_metrics_fissures
        output_tiff_base: préfixe chemin pour les tiffs de sortie
        tile_central_size: taille tuile centrale
        perturbation_mode: (obsolète, ignoré)
        jump_lambdas: amplitudes de saut (en lambda) — SEUL paramètre qui varie
        fraction: fraction FIXE de tuiles perturbées (constante à tous les niveaux)
        selection_mode: 'clusters' (zones contiguës) ou 'random' (dispersé)
        n_clusters: nombre de zones d'erreur contiguës (mode 'clusters')
        buffer_distance: buffer pour métriques spatiales (m)
        viz_fn: fonction create_insar_visualization (optionnel). Si fournie, génère
                une carte InSAR + prédiction pour chaque niveau de perturbation.
        viz_output_base: préfixe chemin pour les PDF de visualisation
        viz_is_wrapped: True pour afficher le fond wrapped, False pour unwrapped
        viz_fixed_extent: emprise fixe (xmin, xmax, ymin, ymax) pour les visus
        viz_zoom_factor: facteur de zoom des visus (1.0 = pas de marge)
        random_state: seed
        verbose: verbosité

    Returns:
        DataFrame avec une ligne par niveau de perturbation:
            [level, name, jump_lambda, fraction, iou, detection_rate,
             mean_dist, false_alarm_rate]
    """
    models = results_cv.get('models', [])
    if len(models) == 0:
        print("    [SKIP robustness] Aucun modèle entraîné dans results_cv")
        return pd.DataFrame()

    levels = make_perturbation_levels(jump_lambdas=jump_lambdas, fraction=fraction)

    # Extraire les positions spatiales des tuiles (pour clusters contigus)
    try:
        tile_positions = extract_tile_positions(ds_all_test)
    except Exception as e:
        if verbose >= 1:
            print(f"    [warn] positions de tuiles indisponibles ({e}), "
                  f"sélection aléatoire dispersée")
        tile_positions = None

    if verbose >= 1:
        print(f"\n{'='*60}")
        print(f"ROBUSTNESS ANALYSIS — Phase Unwrapping Errors")
        print(f"{'='*60}")
        if selection_mode == 'clusters' and tile_positions is not None:
            sel = f"{n_clusters} clusters spatiaux"
        else:
            sel = "aléatoire dispersé"
        print(f"Selection: {sel} | fraction fixe {fraction:.0%} | "
              f"{len(levels)} niveaux | {len(models)} modèles CV réutilisés")

    rows = []

    for lv in levels:
        # 1. Perturber le blind test (unwrapped uniquement)
        if lv['jump_lambda'] == 0.0:
            # Niveau clean : pas de perturbation
            ds_blind_pert = ds_blind
            info = {'n_perturbed': 0}
        else:
            ds_blind_pert, info = perturb_ds_blind(
                ds_blind,
                jump_lambda=lv['jump_lambda'],
                fraction=lv['fraction'],
                selection_mode=selection_mode,
                tile_positions=tile_positions,
                n_clusters=n_clusters,
                random_state=random_state,
                verbose=verbose,
            )

        # 2. Ré-extraire les features sur le blind perturbé
        X_blind_pert, _ = select_input_features(ds_blind_pert, verbose=0)

        # 3. Prédire avec chaque modèle du CV
        # IMPORTANT: reconstruct_raster_from_tiles attend une LISTE d'arrays
        # (un par fold) qu'elle somme en interne via np.sum(axis=0).
        # On reproduit donc le même format que results_cv['y_blind'].
        y_blind_list = []
        for rf in models:
            y_pred_i = rf.predict(X_blind_pert)
            y_pred_i = np.atleast_1d(y_pred_i)  # Forcer en array
            y_blind_list.append(y_pred_i)

        # 4. Reconstruire le raster (reconstruct_fn somme la liste en interne)
        out_tiff = f"{output_tiff_base}_pert_{lv['name']}.tiff"
        reconstruct_fn(
            ds_test=ds_all_test,
            y_predictions=y_blind_list,
            output_path=out_tiff,
            tile_central_size=tile_central_size,
            nodata_value=255,
        )

        # 5. Métriques spatiales
        spatial = spatial_metrics_fn(
            fissures=insar_data_dict['fissures'],
            prediction_path=out_tiff,
            insar_meta=insar_data_dict['meta'],
            buffer_distance=buffer_distance,
            prediction_threshold=None,
        )

        # 6. Visualisation InSAR + prédiction (optionnel)
        #    Appelle create_insar_visualization pour chaque niveau de perturbation,
        #    ce qui produit une carte fond InSAR + overlay prédiction + fissures.
        if viz_fn is not None:
            base = viz_output_base if viz_output_base is not None else output_tiff_base
            viz_out = f"{base}_pert_{lv['name']}_inference.pdf"
            try:
                viz_fn(
                    insar_data_dict=insar_data_dict,
                    prediction_path=out_tiff,
                    output_path=viz_out,
                    is_wrapped=viz_is_wrapped,
                    fixed_extent=viz_fixed_extent,
                    zoom_factor=viz_zoom_factor,
                )
                if verbose >= 1:
                    print(f"      ↳ visualisation: {viz_out}")
            except Exception as e:
                if verbose >= 1:
                    print(f"      [warn] visualisation échouée pour {lv['name']}: {e}")

        row = {
            'level': lv['level'],
            'name': lv['name'],
            'label': lv['label'],
            'jump_lambda': lv['jump_lambda'],
            'fraction': lv['fraction'],
            'n_perturbed': info.get('n_perturbed', 0),
            'iou': spatial.get('iou', np.nan),
            'detection_rate': spatial.get('detection_rate', np.nan),
            'mean_dist': spatial.get('mean_dist_pred_to_fissure', np.nan),
            'false_alarm_rate': spatial.get('false_alarm_rate_per_km2', np.nan),
        }
        rows.append(row)

        if verbose >= 1:
            print(f"  {lv['label']:35s} → IoU={row['iou']:.4f}, "
                  f"DetRate={row['detection_rate']:.2%}")

    df_robustness = pd.DataFrame(rows)

    # Calcul de la dégradation relative par rapport au clean
    if len(df_robustness) > 0 and df_robustness.iloc[0]['jump_lambda'] == 0.0:
        iou_clean = df_robustness.iloc[0]['iou']
        det_clean = df_robustness.iloc[0]['detection_rate']
        if iou_clean > 0:
            df_robustness['iou_retention'] = df_robustness['iou'] / iou_clean
        if det_clean > 0:
            df_robustness['det_retention'] = df_robustness['detection_rate'] / det_clean

    return df_robustness


def plot_robustness_curve(df_robustness, output_path, satellite='', interferogram='',
                          verbose=1):
    """
    Trace la courbe dose-réponse: performance vs amplitude de perturbation.

    Args:
        df_robustness: DataFrame de run_robustness_analysis
        output_path: chemin PDF de sortie
        satellite: nom satellite (titre)
        interferogram: nom interférogramme (titre)
        verbose: verbosité
    """
    if len(df_robustness) == 0:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    x = df_robustness['jump_lambda'].values
    x_labels = df_robustness['name'].values

    # --- Panel 1: IoU et Detection Rate ---
    ax = axes[0]
    ax.plot(x, df_robustness['iou'], 'o-', linewidth=2, markersize=9,
            color='#0047AB', label='IoU')
    ax.plot(x, df_robustness['detection_rate'], 's-', linewidth=2, markersize=9,
            color='#DC143C', label='Detection rate')
    ax.set_xlabel('Phase jump amplitude (fraction of $\\lambda$)', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Classification performance vs unwrapping error', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{xl}\n({xv:.2f}$\\lambda$)' for xl, xv in zip(x_labels, x)],
                       fontsize=9)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.02)

    # --- Panel 2: rétention relative (%) ---
    ax = axes[1]
    if 'iou_retention' in df_robustness.columns:
        ax.plot(x, df_robustness['iou_retention'] * 100, 'o-', linewidth=2,
                markersize=9, color='#0047AB', label='IoU retention')
    if 'det_retention' in df_robustness.columns:
        ax.plot(x, df_robustness['det_retention'] * 100, 's-', linewidth=2,
                markersize=9, color='#DC143C', label='Detection retention')
    ax.axhline(100, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    ax.axhline(80, color='orange', linestyle=':', linewidth=1, alpha=0.5,
               label='80% threshold')
    ax.set_xlabel('Phase jump amplitude (fraction of $\\lambda$)', fontsize=12)
    ax.set_ylabel('Performance retention (%)', fontsize=12)
    ax.set_title('Relative robustness (vs clean baseline)', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{xl}\n({xv:.2f}$\\lambda$)' for xl, xv in zip(x_labels, x)],
                       fontsize=9)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    title = 'Robustness to Phase Unwrapping Errors'
    if satellite:
        title += f' — {satellite}'
    if interferogram:
        title += f'\n{interferogram}'
    fig.suptitle(title, fontsize=13, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    if verbose >= 1:
        print(f"    ✓ Courbe de robustesse: {output_path}")