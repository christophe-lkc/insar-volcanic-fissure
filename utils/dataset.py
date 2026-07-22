import numpy as np
import pandas as pd
from utils.tiff import save_tiff
import os
import rasterio
from shapely.geometry import box

# Functions for tiles dataset creation
# 1. extract_tiles(results, meta, idx_filter, tile_size=27, tile_central=9, verbose=0)
# 2. dataset_creation(tiles, out_dir, version=2, save_plot=False, verbose=0)

def extract_tiles(results, meta, idx_filter, tile_size=27, tile_central=9, verbose=0):
    """
    Extract tiles from InSAR data.

    Parameters:
    - results: list of InSAR data dictionaries.
    - meta: pandas DataFrame with metadata.
    - idx_filter: indices of images to process.
    - tile_size: size of the context tile.
    - tile_central: size of the central tile (0 to disable).
    - verbose: verbosity level.

    Returns:
    - Lists of extracted tiles and associated metadata.
    """

    # Initialize global lists
    all_wrapped_tiles_central = []
    all_unwrapped_tiles_central = []
    all_coh_tiles_central = []
    all_transform_tiles_central = []
    all_wrapped_tiles_context = []
    all_unwrapped_tiles_context = []
    all_coh_tiles_context = []
    all_transform_tiles_context = []
    all_fissure_labels = []
    all_interferogram_names = []
    all_groups = []
    all_dates = []
    all_crs_tiles = []
    all_tile_indices = []

    if tile_central > 0:
        stride = tile_central
        offset = (tile_size - tile_central) // 2
    else:
        stride = tile_size
        offset = None

    # -----------------------
    # PROCESSING
    # -----------------------
    for i in idx_filter:
        insar_row = results[i]
        meta_row = meta.loc[i]
        
        if verbose >= 1:
            print(f" - {i}, {insar_row['date']}, {insar_row['interferogram']}")
            print(f"Tiles pixel size: {tile_size}, stride: {stride}, central tile: {tile_central}")
            print(f"Tiles metric size: {tile_size * round(meta_row['resolution'][0])} m")
        
        wrapped = insar_row['wrapped'][0]
        unwrapped = insar_row['unwrapped'][0]
        # Couche cohérence (peut être (H,W) ou (1,H,W) selon la source)
        coh = insar_row.get('coh')
        if coh is not None:
            coh = np.asarray(coh)
            if coh.ndim == 3:
                coh = coh[0]
        else:
            coh = np.full_like(wrapped, np.nan)
        fissures = insar_row['fissures']
        transform = insar_row['meta']['transform']
        interferogram_name = insar_row['interferogram']
        crs = insar_row['meta']['crs']
        group = meta_row['image_group']
        date = meta_row['date']
        
        n_rows, n_cols = wrapped.shape
        tile_count = 0
        tile_fissure_count = 0
        
        for row in range(0, n_rows - tile_size + 1, stride):
            for col in range(0, n_cols - tile_size + 1, stride):

                # --- contexte (ou patch unique si tile_central == 0)
                wrapped_context = wrapped[row:row + tile_size,
                                        col:col + tile_size]
                unwrapped_context = unwrapped[row:row + tile_size,
                                            col:col + tile_size]
                coh_context = coh[row:row + tile_size,
                                  col:col + tile_size]

                # --- patch central si activé
                if tile_central > 0:
                    wrapped_tile = wrapped_context[
                        offset:offset + tile_central,
                        offset:offset + tile_central
                    ]
                    unwrapped_tile = unwrapped_context[
                        offset:offset + tile_central,
                        offset:offset + tile_central
                    ]
                    coh_tile = coh_context[
                        offset:offset + tile_central,
                        offset:offset + tile_central
                    ]
                    tile_used_size = tile_central
                    row_used = row + offset
                    col_used = col + offset
                else:
                    wrapped_tile = wrapped_context
                    unwrapped_tile = unwrapped_context
                    coh_tile = coh_context
                    tile_used_size = tile_size
                    row_used = row
                    col_used = col

                # --- transform du patch de contexte
                context_transform = rasterio.transform.Affine(
                    transform.a,
                    transform.b,
                    transform.c + col * transform.a,
                    transform.d,
                    transform.e,
                    transform.f + row * transform.e
                )

                # --- transform du patch central (si activé)
                if tile_central > 0:
                    tile_transform = rasterio.transform.Affine(
                        transform.a,
                        transform.b,
                        transform.c + col_used * transform.a,
                        transform.d,
                        transform.e,
                        transform.f + row_used * transform.e
                    )
                else:
                    tile_transform = context_transform

                # --- bounding box
                tile_bounds = rasterio.transform.array_bounds(
                    tile_used_size, tile_used_size, tile_transform
                )
                tile_bbox = box(*tile_bounds)

                # --- label fissure
                has_fissure = False
                if fissures:
                    for fissure_poly in fissures:
                        if tile_bbox.intersects(fissure_poly):
                            has_fissure = True
                            tile_fissure_count += 1
                            break

                fissure_label = 1 if has_fissure else 0

                # --- stockage
                all_wrapped_tiles_central.append(wrapped_tile)
                all_unwrapped_tiles_central.append(unwrapped_tile)
                all_coh_tiles_central.append(coh_tile)
                all_transform_tiles_central.append(tile_transform)
                all_wrapped_tiles_context.append(wrapped_context)
                all_unwrapped_tiles_context.append(unwrapped_context)
                all_coh_tiles_context.append(coh_context)
                all_transform_tiles_context.append(context_transform)
                all_fissure_labels.append(fissure_label)
                all_interferogram_names.append(interferogram_name)
                all_tile_indices.append((i, tile_count))
                all_crs_tiles.append(crs)
                all_groups.append(group)
                all_dates.append(date)
                
                tile_count += 1

        if verbose >= 1:
            print(f"Image {i}: {tile_count} tiles extraites (0: {tile_count-tile_fissure_count}, 1: {tile_fissure_count})")

    if verbose >= 1:
        print("\n=== TOTAL ===")
        print(f"Total tiles: {len(all_wrapped_tiles_central)}")
        print(f"Total tiles avec fissures: {sum(all_fissure_labels)}")
        print(f"Images traitées: {len(idx_filter)}")

    return {
        "wrapped_tiles_central": all_wrapped_tiles_central,
        "unwrapped_tiles_central": all_unwrapped_tiles_central,
        "coh_tiles_central": all_coh_tiles_central,
        "transform_tiles_central": all_transform_tiles_central,
        "wrapped_tiles_context": all_wrapped_tiles_context,
        "unwrapped_tiles_context": all_unwrapped_tiles_context,
        "coh_tiles_context": all_coh_tiles_context,
        "transform_tiles_context": all_transform_tiles_context,
        "fissure_labels": all_fissure_labels,
        "interferogram_names": all_interferogram_names,
        "crs_tiles": all_crs_tiles,
        "tile_indices": all_tile_indices,
        "groups": all_groups,
        "dates": all_dates,
    }
    
    
def dataset_creation(tiles, out_dir, version=2, save_plot=False, verbose=0, ratio=1):
    """
    Create datasets from extracted tiles.

    Parameters:
    - tiles: dictionary with extracted tiles and metadata.
    - out_dir: output directory to save tiles.
    - version: dataset version ('balanced' or 'all').
    - save_plot: whether to save plots of the tiles.
    - verbose: verbosity level.
    - ratio: balanced data ratio
    """

    # Créer un DataFrame avec toutes les tiles
    tiles_df = pd.DataFrame({
        'interferogram': tiles['interferogram_names'],
        'image_idx': [x[0] for x in tiles['tile_indices']],
        'tile_idx': [x[1] for x in tiles['tile_indices']],
        'has_fissure': tiles['fissure_labels'],
        'wrapped_tile_central': tiles['wrapped_tiles_central'],
        'unwrapped_tile_central': tiles['unwrapped_tiles_central'],
        'coh_tile_central': tiles['coh_tiles_central'],
        'transform_tiles_central': tiles['transform_tiles_central'],
        'wrapped_tile_context': tiles['wrapped_tiles_context'],
        'unwrapped_tile_context': tiles['unwrapped_tiles_context'],
        'coh_tile_context': tiles['coh_tiles_context'],
        'transform_tiles_context': tiles['transform_tiles_context'],
        'crs': tiles['crs_tiles'],
        'group': tiles['groups'],
        'date': tiles['dates']
    })

    if verbose >= 1:
        print(f"Dataset initial: {len(tiles_df)} tiles")
        print(f"  - Tiles avec fissures: {tiles_df['has_fissure'].sum()}")
        print(f"  - Tiles sans fissures: {(tiles_df['has_fissure'] == 0).sum()}")

    # =============================================
    # Filtrer les NaN dès le début avec le contexte
    # =============================================
    def has_nan(tile):
        return np.isnan(tile).any()

    tiles_df['has_nan_wrapped'] = tiles_df['wrapped_tile_context'].apply(has_nan)
    tiles_df['has_nan_unwrapped'] = tiles_df['unwrapped_tile_context'].apply(has_nan)
    tiles_df['has_nan_coh'] = tiles_df['coh_tile_context'].apply(has_nan)
    tiles_df['has_nan'] = (tiles_df['has_nan_wrapped']
                           | tiles_df['has_nan_unwrapped']
                           | tiles_df['has_nan_coh'])

    if verbose >= 1:
        print(f"\nTiles avec NaN: {tiles_df['has_nan'].sum()}")

    # Supprimer toutes les tiles avec NaN
    tiles_df_clean = tiles_df[~tiles_df['has_nan']].copy().reset_index(drop=True)

    if verbose >= 1:
        print(f"Dataset après suppression des NaN: {len(tiles_df_clean)} tiles")
        print(f"  - Tiles avec fissures: {tiles_df_clean['has_fissure'].sum()}")
        print(f"  - Tiles sans fissures: {(tiles_df_clean['has_fissure'] == 0).sum()}")


    # ============================================
    # VERSION 1: Toutes les données (sans NaN)
    # ============================================
    dataset_v1 = tiles_df.copy()

    if verbose >= 1:
        print(f"\n{'='*50}")
        print(f"Version 1 (toutes les données avec NaN):\n")
        print(f"  Total tiles: {len(dataset_v1)}")
        print(f"  Tiles avec fissures: {dataset_v1['has_fissure'].sum()}")
        print(f"  Tiles sans fissures: {(dataset_v1['has_fissure'] == 0).sum()}")
        print(f"  Ratio fissure/non-fissure: {dataset_v1['has_fissure'].sum() / len(dataset_v1):.2%}")


    # ============================================
    # VERSION 2: Balanced par image (sans NaN)
    # ============================================
    if verbose >= 1:
        print(f"\n{'='*50}")
        print(f"Version 2 (balanced par image, sans NaN):")

    dataset_v2_list = []

    for img_idx in tiles_df_clean['image_idx'].unique():
        # Filtrer les tiles de cette image
        img_tiles = tiles_df_clean[tiles_df_clean['image_idx'] == img_idx].copy()
        
        # Séparer fissures et non-fissures
        fissure_tiles = img_tiles[img_tiles['has_fissure'] == 1]
        no_fissure_tiles = img_tiles[img_tiles['has_fissure'] == 0]
        
        n_fissure = len(fissure_tiles)
        n_no_fissure = len(no_fissure_tiles)
        
        interferogram_name = img_tiles['interferogram'].iloc[0]
        if verbose >= 1:
            print(f"\nImage {img_idx} ({interferogram_name}):")
            print(f"  Fissures: {n_fissure}, Sans fissures: {n_no_fissure}")
        
        # Prendre toutes les tiles avec fissures
        if n_fissure > 0:
            selected_fissure = fissure_tiles
            dataset_v2_list.append(selected_fissure)

            # Calculer le nombre cible de tiles sans fissures
            n_target_no_fissure = int(n_fissure * ratio)
            
            # Échantillonner selon le ratio
            if n_no_fissure >= n_target_no_fissure:
                selected_no_fissure = no_fissure_tiles.sample(
                    n=n_target_no_fissure, 
                    random_state=42
                )
                dataset_v2_list.append(selected_no_fissure)
                if verbose >= 1:
                    print(f"  ✓ {n_fissure} tiles avec fissures + {n_fissure} tiles sans fissures")
            else:
                # Si on n'a pas assez, prendre toutes les tiles sans fissures
                selected_no_fissure = no_fissure_tiles
                dataset_v2_list.append(selected_no_fissure)
                actual_ratio = n_no_fissure / n_fissure if n_fissure > 0 else 0
                if verbose >= 1:
                    print(f"  ⚠️  Pas assez de tiles sans fissures: {n_fissure} fissures, seulement {n_no_fissure} non-fissures disponibles")
                    print(f"     Ratio réel: {actual_ratio:.2f}:1 (au lieu de {ratio}:1)")
                    
            if save_plot:
                # Combiner les tiles sélectionnées pour cette image
                selected_tiles = pd.concat([selected_fissure, selected_no_fissure], 
                                        ignore_index=True)
                
                # Créer les répertoires
                os.makedirs(f"{out_dir}/{interferogram_name}/wrapped/central", exist_ok=True)
                os.makedirs(f"{out_dir}/{interferogram_name}/unwrapped/central", exist_ok=True)
                os.makedirs(f"{out_dir}/{interferogram_name}/labels/central", exist_ok=True)
                os.makedirs(f"{out_dir}/{interferogram_name}/wrapped/context", exist_ok=True)
                os.makedirs(f"{out_dir}/{interferogram_name}/unwrapped/context", exist_ok=True)
                os.makedirs(f"{out_dir}/{interferogram_name}/labels/context", exist_ok=True)
                
                # Sauvegarder chaque tile sélectionnée
                for idx, row in selected_tiles.iterrows():
                    tile_idx = row['tile_idx']
                    fissure_label = row['has_fissure']
                    wrapped_tile_central = row['wrapped_tile_central']
                    unwrapped_tile_central = row['unwrapped_tile_central']
                    transform_tiles_central = row['transform_tiles_central']
                    wrapped_tile_context = row['wrapped_tile_context']
                    unwrapped_tile_context = row['unwrapped_tile_context']
                    transform_tiles_context = row['transform_tiles_context']
                    tile_crs = row['crs']
                    
                    # Créer la tile de label pour central et context
                    tile_size = wrapped_tile_central.shape[0]  # Taille de la tile
                    label_tile_central = np.full(
                        (tile_size, tile_size),
                        fissure_label,
                        dtype=np.uint8
                    )
                    context_size = wrapped_tile_context.shape[0]  # Taille de la tile
                    label_tile_context = np.full(
                        (context_size, context_size),
                        fissure_label,
                        dtype=np.uint8
                    )
                    
                    # Sauvegarder les 2*trois fichiers
                    save_tiff(
                        f"{out_dir}/{interferogram_name}/wrapped/central/central_{img_idx}_{tile_idx}.tiff",
                        wrapped_tile_central,
                        transform_tiles_central,
                        tile_crs
                    )
                    save_tiff(
                        f"{out_dir}/{interferogram_name}/unwrapped/central/central_{img_idx}_{tile_idx}.tiff",
                        unwrapped_tile_central,
                        transform_tiles_central,
                        tile_crs
                    )
                    save_tiff(
                        f"{out_dir}/{interferogram_name}/labels/central/central_{img_idx}_{tile_idx}.tiff",
                        label_tile_central,
                        transform_tiles_central,
                        tile_crs
                    )
                    save_tiff(
                        f"{out_dir}/{interferogram_name}/wrapped/context/context_{img_idx}_{tile_idx}.tiff",
                        wrapped_tile_context,
                        transform_tiles_context,
                        tile_crs
                    )
                    save_tiff(
                        f"{out_dir}/{interferogram_name}/unwrapped/context/context_{img_idx}_{tile_idx}.tiff",
                        unwrapped_tile_context,
                        transform_tiles_context,
                        tile_crs
                    )
                    save_tiff(
                        f"{out_dir}/{interferogram_name}/labels/context/context_{img_idx}_{tile_idx}.tiff",
                        label_tile_context,
                        transform_tiles_context,
                        tile_crs
                    )
        else:
            if verbose >= 1:
                print(f"  ℹ️  Aucune fissure détectée, image ignorée pour V2")

    dataset_v2 = pd.concat(dataset_v2_list, ignore_index=True)

    if verbose >= 1:
        print(f"\n{'='*50}")
        print(f"Version 2 - Résumé final:")
        print(f"  Total tiles: {len(dataset_v2)}")
        print(f"  Tiles avec fissures: {dataset_v2['has_fissure'].sum()}")
        print(f"  Tiles sans fissures: {(dataset_v2['has_fissure'] == 0).sum()}")
        print(f"  Ratio fissure/non-fissure: {dataset_v2['has_fissure'].sum() / len(dataset_v2):.2%}")
        print(f"  Nombre d'images: {dataset_v2['image_idx'].nunique()}")
        print(f"\nFichiers sauvegardés dans: {out_dir}/")
    
    return dataset_v1, dataset_v2