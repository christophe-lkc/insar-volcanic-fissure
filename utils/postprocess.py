import numpy as np
import rasterio
from rasterio.features import rasterize
from shapely.geometry import mapping
from scipy.spatial.distance import directed_hausdorff
from scipy.ndimage import label, distance_transform_edt

    
def top_features(results, n_top=30, verbose=0):
    
    mean_importances = np.mean(results['feature_importances'], axis=0)
    feature_names = np.array(results['feature_names'])
    
    # Selection of indices
    if n_top == -1:
        indices = np.argsort(mean_importances)[::-1]
        title = "ALL FEATURES"
    else:
        indices = np.argsort(mean_importances)[-n_top:][::-1]
        title = f"TOP {n_top} MOST IMPORTANT FEATURES"

    # Returned data
    selected_features = feature_names[indices]
    selected_importances = mean_importances[indices]

    # Verbose
    if verbose>=1:
        print(f"\n{'='*50}")
        print(title)
        print(f"{'='*50}")
        for rank, (feat, imp) in enumerate(zip(selected_features, selected_importances), 1):
            print(f"{rank:2d}. {feat:50s} {imp:.6f}")

    return {
        "feature_names": selected_features,
        "importances": selected_importances,
        "indices": indices
    }


def calculate_spatial_metrics_fissures(
    fissures,
    prediction_path,
    insar_meta,
    buffer_distance=30,  # in meters
    prediction_threshold=None,  # None = take only max, otherwise threshold
    pixel_size=None  # Pixel size in meters (optional, will be calculated from transform if None)
):
    """
    Computes complete spatial metrics between fissures and predictions.

    Parameters:
    -----------
    fissures : list
        List of shapely geometries of fissures
    prediction_path : str
        Path to the prediction TIFF file
    insar_meta : dict
        InSAR metadata containing 'transform', 'crs', 'shape'
    buffer_distance : float
        Buffer distance around fissures in meters
    prediction_threshold : float or None
        If None, take only max values of predictions
        Otherwise, take all values >= threshold
    pixel_size : float or None
        Pixel size in meters (automatically calculated if None)

    Returns:
    --------
    dict: Dictionary containing all spatial metrics
    """
    
    # ========================================================================
    # 1. READING PREDICTIONS
    # ========================================================================
    print("Reading predictions...")
    with rasterio.open(prediction_path) as src:
        pred_data = src.read(1)
        pred_transform = src.transform
        pred_crs = src.crs
        pred_nodata = src.nodata
    
    # Calculate pixel size if not provided
    if pixel_size is None:
        pixel_size = abs(pred_transform[0])  # Resolution in x (meters)
        print(f"Pixel size: {pixel_size:.2f}m")
    
    # Mask the nodata
    if pred_nodata is not None:
        pred_data = np.where(pred_data == pred_nodata, np.nan, pred_data)
    
    # ========================================================================
    # 2. PREDICTION MASK CREATION
    # ========================================================================
    print("Creating prediction mask...")
    if prediction_threshold is None:
        max_value = np.nanmax(pred_data)
        prediction_mask = (pred_data == max_value).astype(np.uint8)
        print(f"Maximum value found: {max_value}, pixel count: {np.sum(prediction_mask)}")
    else:
        prediction_mask = (pred_data >= prediction_threshold).astype(np.uint8)
        print(f"Pixels >= {prediction_threshold}: {np.sum(prediction_mask)}")
    
    # ========================================================================
    # 3. FISSURE BUFFERING AND RASTERIZATION
    # ========================================================================
    print(f"Buffering fissures ({buffer_distance}m)...")
    buffered_fissures = [fissure.buffer(buffer_distance) for fissure in fissures]
    
    print("Rasterizing fissures...")
    fissure_mask = rasterize(
        [(mapping(geom), 1) for geom in buffered_fissures],
        out_shape=pred_data.shape,
        transform=pred_transform,
        fill=0,
        dtype=np.uint8
    )
    
    # Also rasterize fissures without buffer (exact line)
    fissure_mask_exact = rasterize(
        [(mapping(geom), 1) for geom in fissures],
        out_shape=pred_data.shape,
        transform=pred_transform,
        fill=0,
        dtype=np.uint8
    )
    
    print(f"Buffered fissure pixels: {np.sum(fissure_mask)}")
    print(f"Exact fissure pixels: {np.sum(fissure_mask_exact)}")
    
    # ========================================================================
    # 4. BASIC METRICS (IoU)
    # ========================================================================
    print("\n=== Computing basic metrics ===")
    intersection = np.logical_and(fissure_mask == 1, prediction_mask == 1)
    union = np.logical_or(fissure_mask == 1, prediction_mask == 1)
    
    intersection_count = np.sum(intersection)
    union_count = np.sum(union)
    fissure_pixels = np.sum(fissure_mask)
    prediction_pixels = np.sum(prediction_mask)
    
    iou = intersection_count / union_count if union_count > 0 else 0.0
    
    # Dice coefficient (F1-score spatial)
    dice = 2 * intersection_count / (fissure_pixels + prediction_pixels) if (fissure_pixels + prediction_pixels) > 0 else 0.0
    
    print(f"IoU: {iou:.4f} ({iou*100:.2f}%)")
    print(f"Dice coefficient: {dice:.4f} ({dice*100:.2f}%)")
    
    # ========================================================================
    # 5. DETECTION BY FISSURE SEGMENT
    # ========================================================================
    print("\n=== Analysis by fissure segment ===")
    detected_fissures = 0
    total_fissures = len(fissures)
    fissure_detection_details = []
    
    for idx, fissure in enumerate(fissures):
        # Rasterize this fissure individually
        single_fissure_mask = rasterize(
            [(mapping(fissure.buffer(buffer_distance)), 1)],
            out_shape=pred_data.shape,
            transform=pred_transform,
            fill=0,
            dtype=np.uint8
        )
        
        # Check if at least one prediction pixel touches this fissure
        overlap = np.logical_and(single_fissure_mask == 1, prediction_mask == 1)
        is_detected = np.sum(overlap) > 0
        
        if is_detected:
            detected_fissures += 1
        
        fissure_detection_details.append({
            'fissure_id': idx,
            'detected': is_detected,
            'overlap_pixels': np.sum(overlap),
            'fissure_length_m': fissure.length
        })
    
    detection_rate = detected_fissures / total_fissures if total_fissures > 0 else 0.0
    print(f"Detection rate: {detection_rate:.4f} ({detected_fissures}/{total_fissures} fissures detected)")
    
    # ========================================================================
    # 6. MEAN DISTANCES (Mean Distance Metrics)
    # ========================================================================
    print("\n=== Computing distances ===")
    
    # Distance transform for fissures and predictions
    dist_to_fissure = distance_transform_edt(1 - fissure_mask_exact) * pixel_size
    dist_to_prediction = distance_transform_edt(1 - prediction_mask) * pixel_size
    
    # Mean distance from predictions to nearest fissure
    if prediction_pixels > 0:
        pred_coords = np.argwhere(prediction_mask == 1)
        distances_pred_to_fissure = dist_to_fissure[prediction_mask == 1]
        mean_dist_pred_to_fissure = np.mean(distances_pred_to_fissure)
        median_dist_pred_to_fissure = np.median(distances_pred_to_fissure)
    else:
        mean_dist_pred_to_fissure = np.inf
        median_dist_pred_to_fissure = np.inf
    
    # Mean distance from fissures to nearest prediction
    if fissure_pixels > 0:
        fissure_coords = np.argwhere(fissure_mask_exact == 1)
        distances_fissure_to_pred = dist_to_prediction[fissure_mask_exact == 1]
        mean_dist_fissure_to_pred = np.mean(distances_fissure_to_pred)
        median_dist_fissure_to_pred = np.median(distances_fissure_to_pred)
    else:
        mean_dist_fissure_to_pred = np.inf
        median_dist_fissure_to_pred = np.inf
    
    print(f"Mean distance prediction → fissure: {mean_dist_pred_to_fissure:.2f}m (median: {median_dist_pred_to_fissure:.2f}m)")
    print(f"Mean distance fissure → prediction: {mean_dist_fissure_to_pred:.2f}m (median: {median_dist_fissure_to_pred:.2f}m)")
    
    # ========================================================================
    # 7. HAUSDORFF DISTANCE
    # ========================================================================
    print("\n=== Hausdorff Distance ===")
    
    if prediction_pixels > 0 and fissure_pixels > 0:
        pred_coords = np.argwhere(prediction_mask == 1) * pixel_size
        fissure_coords = np.argwhere(fissure_mask_exact == 1) * pixel_size
        
        # Subsampling if too many points (for performance)
        max_points = 5000
        if len(pred_coords) > max_points:
            pred_coords = pred_coords[np.random.choice(len(pred_coords), max_points, replace=False)]
        if len(fissure_coords) > max_points:
            fissure_coords = fissure_coords[np.random.choice(len(fissure_coords), max_points, replace=False)]
        
        hausdorff_dist = max(
            directed_hausdorff(pred_coords, fissure_coords)[0],
            directed_hausdorff(fissure_coords, pred_coords)[0]
        )
        print(f"Hausdorff distance: {hausdorff_dist:.2f}m")
    else:
        hausdorff_dist = np.inf
        print("Hausdorff distance: Not computable (empty mask)")
    
    # ========================================================================
    # 8. SPATIAL FALSE POSITIVES (False Alarm Density)
    # ========================================================================
    print("\n=== Analysis of false positives ===")
    
    false_positives = np.logical_and(prediction_mask == 1, fissure_mask == 0)
    false_positive_count = np.sum(false_positives)
    
    # Calculate total area in km²
    total_area_km2 = (pred_data.shape[0] * pred_data.shape[1] * pixel_size * pixel_size) / 1e6
    false_alarm_rate_per_km2 = false_positive_count / total_area_km2 if total_area_km2 > 0 else 0.0
    
    print(f"False positives: {false_positive_count} pixels ({false_positive_count * pixel_size * pixel_size / 1e6:.4f} km²)")
    print(f"False alarm rate: {false_alarm_rate_per_km2:.2f} pixels/km²")
    
    # ========================================================================
    # 9. CONNECTED COMPONENTS ANALYSIS
    # ========================================================================
    print("\n=== Connected components analysis ===")
    
    # Label connected components of predictions
    labeled_predictions, num_pred_components = label(prediction_mask)

    # Label connected components of fissures
    labeled_fissures, num_fissure_components = label(fissure_mask_exact)
    
    print(f"Number of prediction components: {num_pred_components}")
    print(f"Number of real fissure components: {num_fissure_components}")
    
    # Analyze which prediction components touch fissures
    pred_components_touching_fissures = 0
    for comp_id in range(1, num_pred_components + 1):
        comp_mask = (labeled_predictions == comp_id)
        if np.any(np.logical_and(comp_mask, fissure_mask == 1)):
            pred_components_touching_fissures += 1
    
    component_precision = pred_components_touching_fissures / num_pred_components if num_pred_components > 0 else 0.0
    print(f"Component precision: {component_precision:.4f} ({pred_components_touching_fissures}/{num_pred_components})")
    
    # ========================================================================
    # 10. ASSEMBLY OF RESULTS
    # ========================================================================
    results = {
        # Basic metrics
        'iou': iou,
        'dice_coefficient': dice,
        'intersection_pixels': intersection_count,
        'union_pixels': union_count,
        'fissure_pixels': fissure_pixels,
        'prediction_pixels': prediction_pixels,

        # Detection by segment
        'detection_rate': detection_rate,
        'detected_fissures': detected_fissures,
        'total_fissures': total_fissures,
        'fissure_detection_details': fissure_detection_details,

        # Distance metrics
        'mean_distance_pred_to_fissure_m': mean_dist_pred_to_fissure,
        'median_distance_pred_to_fissure_m': median_dist_pred_to_fissure,
        'mean_distance_fissure_to_pred_m': mean_dist_fissure_to_pred,
        'median_distance_fissure_to_pred_m': median_dist_fissure_to_pred,
        'hausdorff_distance_m': hausdorff_dist,

        # False positives
        'false_positive_pixels': false_positive_count,
        'false_alarm_rate_per_km2': false_alarm_rate_per_km2,
        'total_area_km2': total_area_km2,

        # Connected components
        'num_prediction_components': num_pred_components,
        'num_fissure_components': num_fissure_components,
        'component_precision': component_precision,

        # Masks for visualization
        'fissure_mask': fissure_mask,
        'fissure_mask_exact': fissure_mask_exact,
        'prediction_mask': prediction_mask,
        'intersection_mask': intersection.astype(np.uint8),
        'union_mask': union.astype(np.uint8),
        'false_positive_mask': false_positives.astype(np.uint8),

        # Parameters
        'buffer_distance_m': buffer_distance,
        'pixel_size_m': pixel_size,
        'prediction_threshold': prediction_threshold
    }
    
    # ========================================================================
    # FINAL SUMMARY
    # ========================================================================
    print("\n" + "="*60)
    print("SUMMARY OF SPATIAL METRICS")
    print("="*60)
    print(f"IoU: {iou:.4f} | Dice: {dice:.4f}")
    print(f"Detection rate: {detection_rate:.2%} ({detected_fissures}/{total_fissures})")
    print(f"Mean distance pred→fissure: {mean_dist_pred_to_fissure:.1f}m")
    print(f"Mean distance fissure→pred: {mean_dist_fissure_to_pred:.1f}m")
    print(f"False alarms: {false_alarm_rate_per_km2:.1f} pixels/km²")
    print(f"Component precision: {component_precision:.2%}")
    print("="*60 + "\n")
    
    return results