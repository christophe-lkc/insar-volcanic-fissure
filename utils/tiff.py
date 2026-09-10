import os
import rasterio
import numpy as np
from rasterio.transform import Affine
from affine import Affine as AffineBase

def compute_global_extent(results):
    """Computes the extent encompassing all interferograms"""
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
    Reconstructs a complete raster image from predictions on central tiles.

    Parameters:
    -----------
    ds_test : DataFrame
        DataFrame containing tile metadata with columns:
        - 'transform_tiles_central': transform of each central tile
        - 'crs': coordinate system
    y_predictions : array-like
        Predictions for each central tile (same order as ds_test)
    output_path : str
        Output path for the TIFF file
    tile_central_size : int
        Central tile size (default: 9)
    nodata_value : float
        Value for pixels with no data

    Returns:
    --------
    dict : Information on the reconstructed image
    """
    
    y_blind_sum = np.sum(y_predictions, axis=0)
    y_pred = y_blind_sum.astype(int)
    
    # Check data consistency
    if len(y_pred) != len(ds_test):
        raise ValueError(f"Number of predictions ({len(y_pred)}) != number of tiles ({len(ds_test)})")
    
    # Extract necessary information
    transforms = ds_test['transform_tiles_central'].values
    crs = ds_test['crs'].iloc[0]  # Assume same CRS for all tiles

    # Calculate coordinates for each tile
    coords = []
    for transform in transforms:
        # Extract coordinates of top-left corner
        if isinstance(transform, (list, tuple)):
            # If transform is stored as list/tuple (a, b, c, d, e, f)
            x_min = transform[2]
            y_max = transform[5]
        elif isinstance(transform, (Affine, AffineBase)):
            x_min = transform.c
            y_max = transform.f
        else:
            # Try using it directly
            x_min = transform[2]
            y_max = transform[5]
        
        coords.append((x_min, y_max))
    
    coords = np.array(coords)

    # Determine global extent of image
    # Find min/max coordinates
    x_min_global = coords[:, 0].min()
    y_max_global = coords[:, 1].max()
    x_max_global = coords[:, 0].max()
    y_min_global = coords[:, 1].min()

    # Calculate resolution (pixel size) from first transform
    first_transform = transforms[0]
    if isinstance(first_transform, (list, tuple)):
        pixel_width = first_transform[0]
        pixel_height = -first_transform[4]  # Negative because y decreases
    elif isinstance(first_transform, (Affine, AffineBase)):
        pixel_width = first_transform.a
        pixel_height = -first_transform.e
    else:
        pixel_width = first_transform[0]
        pixel_height = -first_transform[4]
    
    # Calculate dimensions of complete image
    # Add tile_central_size as we must include the last tile
    width = int(np.ceil((x_max_global - x_min_global) / pixel_width)) + tile_central_size
    height = int(np.ceil((y_max_global - y_min_global) / pixel_height)) + tile_central_size

    print(f"Image reconstruction: {width}x{height} pixels")
    print(f"Resolution: {pixel_width}x{pixel_height}")
    print(f"Extent: X[{x_min_global}, {x_max_global}], Y[{y_min_global}, {y_max_global}]")
    
    # Initialize output image
    output_image = np.full((height, width), nodata_value, dtype=np.uint8)  # uint8 for binary
    count_image = np.zeros((height, width), dtype=np.int32)  # To handle overlaps

    # Fill image with predictions
    for i, (transform, pred) in enumerate(zip(transforms, y_pred)):
        # Calculate position of this tile in global image
        if isinstance(transform, (list, tuple)):
            x_tile = transform[2]
            y_tile = transform[5]
        elif isinstance(transform, (Affine, AffineBase)):
            x_tile = transform.c
            y_tile = transform.f
        else:
            x_tile = transform[2]
            y_tile = transform[5]
        
        # Convert to pixel indices
        col = int(np.round((x_tile - x_min_global) / pixel_width))
        row = int(np.round((y_max_global - y_tile) / pixel_height))

        # Check bounds
        if (0 <= row < height - tile_central_size and
            0 <= col < width - tile_central_size):
            # Fill central tile zone with prediction
            output_image[row:row+tile_central_size, col:col+tile_central_size] = pred
            count_image[row:row+tile_central_size, col:col+tile_central_size] += 1

    # Create global transform
    global_transform = Affine(pixel_width, 0, x_min_global,
                              0, -pixel_height, y_max_global)
    
    # Save the image
    save_tiff(
        path=output_path,
        array=output_image,
        transform=global_transform,
        crs=crs,
        nodata=nodata_value
    )

    print(f"Image saved: {output_path}")

    # Statistics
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

