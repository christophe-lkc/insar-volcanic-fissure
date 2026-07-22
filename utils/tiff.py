import os
import rasterio
import numpy as np
from rasterio.transform import Affine
from affine import Affine as AffineBase

def compute_global_extent(results):
    """Calcule l'emprise englobant tous les interférogrammes"""
    xmin_global = float('inf')
    xmax_global = float('-inf')
    ymin_global = float('inf')
    ymax_global = float('-inf')
    
    for result in results:
        bounds = result['meta']['bounds']
        xmin_global = min(xmin_global, bounds.left)
        xmax_global = max(xmax_global, bounds.right)
        ymin_global = min(ymin_global, bounds.bottom)
        ymax_global = max(ymax_global, bounds.top)
    
    return (xmin_global, xmax_global, ymin_global, ymax_global)

def save_tiff(path, array, transform, crs, nodata=None, dtype=None, compress="lzw"):
    if dtype is None:
        dtype = array.dtype

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype=dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
        compress=compress,
    ) as dst:
        dst.write(array, 1)


def reconstruct_raster_from_tiles(ds_test, y_predictions, output_path, 
                                   tile_central_size=9, nodata_value=-1):
    """
    Reconstruit une image raster complète à partir des prédictions sur tiles centrales.
    
    Parameters:
    -----------
    ds_test : DataFrame
        DataFrame contenant les métadonnées des tiles avec colonnes:
        - 'transform_tiles_central': transform de chaque tile centrale
        - 'crs': système de coordonnées
    y_predictions : array-like
        Prédictions pour chaque tile centrale (même ordre que ds_test)
    output_path : str
        Chemin de sortie pour le fichier TIFF
    tile_central_size : int
        Taille de la tile centrale (défaut: 9)
    nodata_value : float
        Valeur pour les pixels sans données
    
    Returns:
    --------
    dict : Informations sur l'image reconstruite
    """
    
    y_blind_sum = np.sum(y_predictions, axis=0)
    y_pred = y_blind_sum.astype(int)
    
    # Vérifier la cohérence des données
    if len(y_pred) != len(ds_test):
        raise ValueError(f"Nombre de prédictions ({len(y_pred)}) != nombre de tiles ({len(ds_test)})")
    
    # Extraire les informations nécessaires
    transforms = ds_test['transform_tiles_central'].values
    crs = ds_test['crs'].iloc[0]  # Supposer même CRS pour toutes les tiles
    
    # Calculer les coordonnées de chaque tile
    coords = []
    for transform in transforms:
        # Extraire les coordonnées du coin supérieur gauche
        if isinstance(transform, (list, tuple)):
            # Si transform est stocké comme liste/tuple (a, b, c, d, e, f)
            x_min = transform[2]
            y_max = transform[5]
        elif isinstance(transform, (Affine, AffineBase)):
            x_min = transform.c
            y_max = transform.f
        else:
            # Essayer de l'utiliser directement
            x_min = transform[2]
            y_max = transform[5]
        
        coords.append((x_min, y_max))
    
    coords = np.array(coords)
    
    # Déterminer l'étendue globale de l'image
    # Trouver les coordonnées min/max
    x_min_global = coords[:, 0].min()
    y_max_global = coords[:, 1].max()
    x_max_global = coords[:, 0].max()
    y_min_global = coords[:, 1].min()
    
    # Calculer la résolution (pixel size) à partir du premier transform
    first_transform = transforms[0]
    if isinstance(first_transform, (list, tuple)):
        pixel_width = first_transform[0]
        pixel_height = -first_transform[4]  # Négatif car y décroît
    elif isinstance(first_transform, (Affine, AffineBase)):
        pixel_width = first_transform.a
        pixel_height = -first_transform.e
    else:
        pixel_width = first_transform[0]
        pixel_height = -first_transform[4]
    
    # Calculer les dimensions de l'image complète
    # Ajouter tile_central_size car on doit inclure la dernière tile
    width = int(np.ceil((x_max_global - x_min_global) / pixel_width)) + tile_central_size
    height = int(np.ceil((y_max_global - y_min_global) / pixel_height)) + tile_central_size
    
    print(f"Reconstruction de l'image: {width}x{height} pixels")
    print(f"Résolution: {pixel_width}x{pixel_height}")
    print(f"Étendue: X[{x_min_global}, {x_max_global}], Y[{y_min_global}, {y_max_global}]")
    
    # Initialiser l'image de sortie
    output_image = np.full((height, width), nodata_value, dtype=np.uint8)  # uint8 pour binaire
    count_image = np.zeros((height, width), dtype=np.int32)  # Pour gérer les chevauchements
    
    # Remplir l'image avec les prédictions
    for i, (transform, pred) in enumerate(zip(transforms, y_pred)):
        # Calculer la position de cette tile dans l'image globale
        if isinstance(transform, (list, tuple)):
            x_tile = transform[2]
            y_tile = transform[5]
        elif isinstance(transform, (Affine, AffineBase)):
            x_tile = transform.c
            y_tile = transform.f
        else:
            x_tile = transform[2]
            y_tile = transform[5]
        
        # Convertir en indices de pixels
        col = int(np.round((x_tile - x_min_global) / pixel_width))
        row = int(np.round((y_max_global - y_tile) / pixel_height))
        
        # Vérifier les limites
        if (0 <= row < height - tile_central_size and 
            0 <= col < width - tile_central_size):
            # Remplir la zone de la tile centrale avec la prédiction
            output_image[row:row+tile_central_size, col:col+tile_central_size] = pred
            count_image[row:row+tile_central_size, col:col+tile_central_size] += 1
    
    # Créer le transform global
    global_transform = Affine(pixel_width, 0, x_min_global,
                              0, -pixel_height, y_max_global)
    
    # Sauvegarder l'image
    save_tiff(
        path=output_path,
        array=output_image,
        transform=global_transform,
        crs=crs,
        nodata=nodata_value
    )
    
    print(f"Image sauvegardée: {output_path}")
    
    # Statistiques
    valid_pixels = np.sum(count_image > 0)
    coverage = valid_pixels / (height * width) * 100
    
    info = {
        'output_path': output_path,
        'width': width,
        'height': height,
        'transform': global_transform,
        'crs': crs,
        'n_tiles': len(y_pred),
        'coverage_percent': coverage,
        'valid_pixels': valid_pixels,
        'pred_min': np.min(y_pred),
        'pred_max': np.max(y_pred),
        'pred_mean': np.mean(y_pred)
    }
    
    return output_image, global_transform, info

