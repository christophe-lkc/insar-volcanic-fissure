import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm
import contextily as ctx
from pathlib import Path
from pyproj import Transformer
import seaborn as sns
from sklearn.metrics import roc_auc_score, roc_curve
import rasterio
from matplotlib_scalebar.scalebar import ScaleBar
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.ticker as ticker
import matplotlib.patheffects as pe

## List of functions
# get_extent_from_meta
# create_cyclic_colormap
# plot_cv_results
# find_interferogram_in_results
# create_insar_visualization
# create_visualization_from_pipeline
# visualize_iou

plt.rcParams.update(
    {
        "font.family": "serif",  # use serif/main font for text elements
        "text.usetex": True,  # use inline math for ticks
        "pgf.texsystem": "pdflatex",
        "pgf.preamble": "\n".join(
            [
                r"\usepackage[utf8x]{inputenc}",
                r"\usepackage[T1]{fontenc}",
                r"\usepackage{cmbright}",
            ]
        ),
    }
)

def get_extent_from_meta(meta):
    """
    Calculate extent from metadata (bounds or transform).
    Returns (extent_utm, extent_wgs84, crs_utm)
    """
    bounds = meta.get('bounds')
    crs = meta.get('crs')
    
    if bounds is None:
        # Compute from transform if bounds does not exist
        transform = meta.get('transform')
        width = meta.get('width')
        height = meta.get('height')
        
        if transform and width and height:
            left = transform.c
            top = transform.f
            right = left + transform.a * width
            bottom = top + transform.e * height
            extent_utm = [left, right, bottom, top]
        else:
            return None, None, None
    else:
        # Use bounds directly
        extent_utm = [bounds.left, bounds.right, bounds.bottom, bounds.top]
    
    # Detect UTM CRS
    if crs is None:
        print("CRS not found in metadata")
        return extent_utm, None, None

    # Extract EPSG code from CRS
    crs_str = str(crs)
    if 'EPSG","32740"' in crs_str or 'UTM zone 40S' in crs_str:
        epsg_code = 'EPSG:32740'
    else:
        # Try automatic extraction
        try:
            epsg_code = crs.to_epsg()
            if epsg_code:
                epsg_code = f'EPSG:{epsg_code}'
            else:
                epsg_code = 'EPSG:32740'  # Fallback
        except:
            epsg_code = 'EPSG:32740'
    
    print(f"  Detected CRS: {epsg_code}")

    # Reproject to WGS84 (EPSG:4326) for contextily
    transformer = Transformer.from_crs(epsg_code, 'EPSG:4326', always_xy=True)

    # Transform corners
    lon_min, lat_min = transformer.transform(extent_utm[0], extent_utm[2])
    lon_max, lat_max = transformer.transform(extent_utm[1], extent_utm[3])
    
    extent_wgs84 = [lon_min, lon_max, lat_min, lat_max]
    
    return extent_utm, extent_wgs84, epsg_code

def create_cyclic_colormap():
    """Create cyclic colormap for wrapped data (-pi to pi)"""
    colors = ['blue', 'cyan', 'yellow', 'red', 'magenta', 'blue']
    n_bins = 256
    cmap = LinearSegmentedColormap.from_list('cyclic', colors, N=n_bins)
    return cmap

def plot_cv_results(results, save_path=None, file_name=None, verbose=0):
    """Visualize CV results and return subplot data"""
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

    data_dict = {}  # dictionary to store subplot data

    # 1. Metrics per fold
    ax1 = fig.add_subplot(gs[0, :2])
    metrics_df = results['metrics_summary']
    metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1']
    x = np.arange(len(metrics_df))
    width = 0.2

    for i, metric in enumerate(metrics_to_plot):
        ax1.bar(x + i*width, metrics_df[metric], width, label=metric.capitalize())

    ax1.set_xlabel('Fold')
    ax1.set_ylabel('Score')
    ax1.set_title('Metrics per Fold')
    ax1.set_xticks(x + width * 1.5)
    ax1.set_xticklabels(metrics_df['fold'])
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    data_dict['metrics_per_fold'] = metrics_df[metrics_to_plot].copy()

    # 2. Global confusion matrix
    ax2 = fig.add_subplot(gs[0, 2])
    cm = results['cm_global']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax2,
                xticklabels=['Non-fissure', 'Fissure'],
                yticklabels=['Non-fissure', 'Fissure'])
    ax2.set_title('Confusion Matrix')
    ax2.set_ylabel('True label')
    ax2.set_xlabel('Prediction')

    data_dict['confusion_matrix'] = cm.copy()

    # 3. Metrics distribution
    ax3 = fig.add_subplot(gs[1, 0])
    if len(metrics_df) > 0:
        metrics_df[metrics_to_plot].boxplot(ax=ax3)
    else:
        # No CV folds (e.g. a single image_group - CV was skipped upstream)
        ax3.text(0.5, 0.5, 'No CV folds\n(single group)',
                 ha='center', va='center', transform=ax3.transAxes)
    ax3.set_ylabel('Score')
    ax3.set_title('Metrics Distribution')
    ax3.grid(True, alpha=0.3)

    data_dict['metrics_distribution'] = metrics_df[metrics_to_plot].copy()

    # 4. ROC curve
    ax4 = fig.add_subplot(gs[1, 1])
    y_true = np.array(results['y_true'])
    y_proba = np.array(results['y_proba'])

    roc_data = {}
    if len(np.unique(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)
        ax4.plot(fpr, tpr, label=f'ROC (AUC = {auc:.3f})', linewidth=2)
        ax4.plot([0, 1], [0, 1], 'k--', label='Random')
        ax4.set_xlabel('False Positive Rate')
        ax4.set_ylabel('True Positive Rate')
        ax4.set_title('ROC Curve (Global)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        roc_data['fpr'] = fpr
        roc_data['tpr'] = tpr
        roc_data['auc'] = auc

    data_dict['roc_curve'] = roc_data

    # 5. Top feature importances
    ax5 = fig.add_subplot(gs[1:3, 2])
    mean_importances = np.mean(results['feature_importances'], axis=0)
    feature_names = results['feature_names']

    indices = np.argsort(mean_importances)[-30:]
    top_features = [feature_names[i] for i in indices]
    top_importances = mean_importances[indices]

    ax5.barh(range(len(top_features)), top_importances)
    ax5.set_yticks(range(len(top_features)))
    ax5.set_yticklabels(top_features, fontsize=8)
    ax5.set_xlabel('Importance')
    ax5.set_title('Top Feature Importances')
    ax5.grid(True, alpha=0.3, axis='x')
    ax5.tick_params(axis='y', pad=-200)
    ax5.yaxis.tick_right()
    ax5.yaxis.set_label_position("right")
    ax5.tick_params(axis='y', direction='in', length=0)

    data_dict['top_feature_importances'] = {'features': top_features, 'importances': top_importances}

    # 6. Feature importances by category
    ax6 = fig.add_subplot(gs[2, :2])
    categories = {'wrap_central': [], 'unwrap_central': [], 'wrap_context': [], 'unwrap_context': []}
    for i, name in enumerate(feature_names):
        imp = mean_importances[i]
        if name.startswith('wrap_central_'):
            categories['wrap_central'].append(imp)
        elif name.startswith('unwrap_central_'):
            categories['unwrap_central'].append(imp)
        elif name.startswith('wrap_context_'):
            categories['wrap_context'].append(imp)
        elif name.startswith('unwrap_context_'):
            categories['unwrap_context'].append(imp)

    cat_names = list(categories.keys())
    cat_means = [np.mean(categories[cat]) if categories[cat] else 0 for cat in cat_names]
    cat_stds = [np.std(categories[cat]) if categories[cat] else 0 for cat in cat_names]

    x_pos = np.arange(len(cat_names))
    ax6.bar(x_pos, cat_means, yerr=cat_stds, capsize=5, alpha=0.7)
    ax6.set_xticks(x_pos)
    ax6.set_xticklabels(['Wrapped_central', 'Unwrapped_central', 'Wrapped_context', 'Unwrapped_context'])
    ax6.set_ylabel('Average importance')
    ax6.set_title('Feature Importance by Category')
    ax6.grid(True, alpha=0.3, axis='y')

    data_dict['feature_importances_by_category'] = {
        'categories': cat_names,
        'means': cat_means,
        'stds': cat_stds
    }

    plt.tight_layout()
    plt.savefig(f"{save_path}/{file_name}", dpi=300, bbox_inches='tight', format='pdf')
    plt.close()
    #plt.show()
        
    return data_dict

def find_interferogram_in_results(results, interferogram_name):
    """
    Find the element in results that corresponds to interferogram_name

    Parameters:
    -----------
    results : list
        List of results
    interferogram_name : str
        Name of the interferogram to search for

    Returns:
    --------
    dict or None
    """
    for result in results:
        if result['interferogram'] == interferogram_name:
            return result
    return None

def create_insar_visualization(
    insar_data_dict,
    prediction_path,
    output_path,
    is_wrapped=True,
    alpha_insar=0.5,
    alpha_prediction=0.5,
    figsize=(9, 8),
    dpi=300,
    fixed_extent=None, #(xmin, xmax, ymin, ymax) or None
    zoom_factor=0.0
):
    """
    Create complete InSAR visualization with satellite background.

    Parameters:
    -----------
    insar_data_dict : dict
        Dictionary from results containing 'wrapped', 'unwrapped', 'fissures', 'meta'
    prediction_path : str
        Path to prediction TIFF file
    output_path : str
        Output path to save the image
    is_wrapped : bool
        True if wrapped data (-pi to pi), False if unwrapped
    alpha_insar : float
        InSAR transparency (0-1)
    alpha_prediction : float
        Prediction transparency (0-1)
    figsize : tuple
        Figure size
    dpi : int
        Output image resolution
    fixed_extent : tuple or None
        Fixed extent (xmin, xmax, ymin, ymax) in CRS coordinates.
        If None, uses InSAR data extent.
    zoom_factor : float
        Zoom factor (margin) to apply.
        1 = no margin, 1.1 = 10% margin on each side
    """

    # Extract InSAR data
    if is_wrapped is True:
        insar_data = insar_data_dict['wrapped'][0]  # Premier channel
    elif is_wrapped == 'coh':
        insar_data = insar_data_dict['coh'][0]
    else:
        insar_data = insar_data_dict['unwrapped'][0]
    
    insar_meta = insar_data_dict['meta']
    insar_transform = insar_meta['transform']
    insar_crs = insar_meta['crs']
    insar_bounds = insar_meta['bounds']
    fissures = insar_data_dict['fissures']

    # Read prediction data
    with rasterio.open(prediction_path) as src:
        pred_data = src.read(1)
        pred_transform = src.transform
        pred_crs = src.crs
        pred_nodata = src.nodata
        pred_bounds = src.bounds

    # Mask nodata values
    insar_data = np.ma.masked_invalid(insar_data)
    
    if pred_nodata is not None:
        pred_mask = pred_data == pred_nodata
        pred_data = np.ma.masked_where(pred_mask, pred_data)

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # 2. Overlay 1: InSAR image
    print("Adding InSAR image...")
    norm_insar = None
    if is_wrapped is True:
        cmap_insar = create_cyclic_colormap()
        vmin_insar, vmax_insar = -np.pi, np.pi
        label_insar = "Wrapped phase (rad)"
    elif is_wrapped == 'coh':
        cmap_insar = 'viridis'
        vmin_insar, vmax_insar = 0.0, 1.0
        label_insar = "Coherence"
    else:
        # Diverging colormap with white ALWAYS pinned to 0.
        # .compressed() returns a plain writable array of the valid (non-masked)
        # values - calling percentile directly on the masked array can fail with
        # "output array is read-only" on newer numpy versions.
        valid_insar_data = insar_data.compressed()
        vmin_data = np.percentile(valid_insar_data, 2)
        vmax_data = np.percentile(valid_insar_data, 98)
        label_insar = "Unwrapped phase (cm)"
        blue, white, red = '#08306b', '#ffffff', '#a50026'
        if vmin_data < 0 < vmax_data:
            # Data spans zero: full blue-white-red, centered exactly on 0
            cmap_insar = LinearSegmentedColormap.from_list('bwr0', [blue, white, red])
            norm_insar = TwoSlopeNorm(vmin=vmin_data, vcenter=0, vmax=vmax_data)
            vmin_insar = vmax_insar = None
        elif vmax_data <= 0:
            # All negative: blue -> white only (white reserved for 0)
            cmap_insar = LinearSegmentedColormap.from_list('bw0', [blue, white])
            vmin_insar, vmax_insar = vmin_data, 0.0
            norm_insar = None
        else:
            # All positive: white -> red only (white reserved for 0)
            cmap_insar = LinearSegmentedColormap.from_list('wr0', [white, red])
            vmin_insar, vmax_insar = 0.0, vmax_data
            norm_insar = None

    # Display InSAR
    extent_insar = [
        insar_bounds.left, insar_bounds.right,
        insar_bounds.bottom, insar_bounds.top
    ]
    
    im_insar = ax.imshow(
        insar_data,
        extent=extent_insar,
        cmap=cmap_insar,
        norm=norm_insar,
        vmin=None if norm_insar is not None else vmin_insar,
        vmax=None if norm_insar is not None else vmax_insar,
        alpha=alpha_insar,
        zorder=2,
        origin='upper'
    )

    # Create dedicated axes for each colorbar
    divider = make_axes_locatable(ax)

    # InSAR colorbar (left)
    cax_insar = divider.append_axes("left", size="3%", pad=1)
    cbar_insar = plt.colorbar(
        im_insar,
        cax=cax_insar,
        orientation='vertical',
        location='left',
        label=label_insar
        # shrink=0.9,
        # fraction=0.0335,
        # pad=0.12
    )
    cbar_insar.ax.yaxis.set_label_position('left')
    cbar_insar.ax.yaxis.set_ticks_position('left')
    cbar_insar.set_label(label_insar, fontsize=14, labelpad=5)
    cbar_insar.ax.tick_params(labelsize=13)
    if is_wrapped is True:
        cbar_insar.set_ticks([-np.pi, -np.pi/2, 0, np.pi/2, np.pi])
        cbar_insar.set_ticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])

    # 1. Add satellite background (Esri World Imagery)
    try:
        ctx.add_basemap(
            ax,
            crs=pred_crs,
            source=ctx.providers.Esri.WorldImagery,
            attribution=False,
            alpha=1.0,
            zorder=1,
            zoom='auto'
        )
    except Exception as e:
        print(f"Warning: Unable to load satellite background: {e}")
        ax.set_facecolor('lightgray')

    # 3. Overlay 2: Prediction
    print("Adding prediction...")
    vmin_pred = np.nanmin(pred_data)
    vmax_pred = np.nanmax(pred_data)
    
    extent_pred = [
        pred_bounds.left, pred_bounds.right,
        pred_bounds.bottom, pred_bounds.top
    ]
    
    cmap_pred = LinearSegmentedColormap.from_list(
        'white_grey_black', ['#ffffff', '#808080', '#000000']
    )
    im_pred = ax.imshow(
        pred_data,
        extent=extent_pred,
        cmap=cmap_pred,
        vmin=vmin_pred,
        vmax=vmax_pred,
        alpha=alpha_prediction,
        zorder=3,
        origin='upper'
    )

    # Add black border around prediction extent
    # rect = Rectangle(
    #     (pred_bounds.left, pred_bounds.bottom),
    #     pred_bounds.right - pred_bounds.left,
    #     pred_bounds.top - pred_bounds.bottom,
    #     linewidth=1,
    #     edgecolor='white',
    #     facecolor='none',
    #     zorder=4
    # )
    # ax.add_patch(rect)

    # Prediction colorbar (right)
    cax_pred = divider.append_axes("right", size="3%", pad=0.15)
    cbar_pred = plt.colorbar(
        im_pred,
        cax=cax_pred,
        orientation='vertical'
        # shrink=0.75,
        # fraction=0.04,
        # pad=0.035,
    )
    cbar_pred.locator = ticker.MaxNLocator(integer=True)
    cbar_pred.update_ticks()
    cbar_pred.set_label('Prediction', fontsize=14, labelpad=10)
    cbar_pred.ax.tick_params(labelsize=13)

    # 4. Add fissures (shapefiles)
    if fissures is not None and len(fissures) > 0:
        print(f"Adding {len(fissures)} fissure(s)...")

        for i, fissure in enumerate(fissures):
            # Extract shapefile coordinates
            if hasattr(fissure, 'exterior'):
                # It is a Polygon
                coords = np.array(fissure.exterior.coords)
            elif hasattr(fissure, 'coords'):
                # It is a LineString
                coords = np.array(fissure.coords)
            else:
                # Try to handle as generic shapely object
                try:
                    coords = np.array(fissure.coords)
                except:
                    continue

            # Plot fissure
            ax.plot(
                coords[:, 0],
                coords[:, 1],
                color='white',
                linewidth=0.75,
                linestyle='-',
                zorder=5,
                path_effects=[
                    pe.Stroke(linewidth=2, foreground='black'),
                    pe.Normal()
                ],
                label='Fissure' if i == 0 else None  # Label only for the first
            )

        # Legend inside
        ax.legend(
            loc='upper left',
            framealpha=0.9,
            fontsize=13,
            fancybox=True,
            shadow=False
        )

    # 5. Add scale bar
    print("Adding scale bar...")
    try:
        # Calculate resolution in meters
        pixel_size_meters = abs(insar_transform.a/insar_transform.a)

        scalebar = ScaleBar(
            pixel_size_meters,
            location='lower right',
            box_alpha=0.75,
            scale_loc='top',
            font_properties={'size': 14},
            color='black',
            box_color='white'
        )
        ax.add_artist(scalebar)
    except Exception as e:
        print(f"Unable to add scale bar: {e}")

    # Configure axes
    ax.set_xlabel('Easting (m)', fontsize=14)
    ax.set_ylabel('Northing (m)', fontsize=14)
    ax.tick_params(axis='both', labelsize=14)

    # Title with info
    #title = f"InSAR name: {insar_data_dict['interferogram']}\n"
    title = f"Satellite: {insar_data_dict['satellite']} | Eruption date: {insar_data_dict['date'].strftime('%Y-%m-%d')}"
    ax.set_title(title, fontsize=14, pad=10)

    # Configure spatial limits with zoom
    if fixed_extent is not None:
        # Use provided fixed extent
        xmin, xmax, ymin, ymax = fixed_extent
    else:
        # Default: use InSAR data extent
        xmin = insar_bounds.left
        xmax = insar_bounds.right
        ymin = insar_bounds.bottom
        ymax = insar_bounds.top

    # Apply zoom/margin in all cases
    width = xmax - xmin
    height = ymax - ymin

    margin_x = width * (zoom_factor-1)
    margin_y = height * (zoom_factor-1)

    ax.set_xlim(xmin - margin_x, xmax + margin_x)
    ax.set_ylim(ymin - margin_y, ymax + margin_y)

    # Save
    plt.tight_layout()
    print(f"Saving image: {output_path}")
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close()
    #plt.show()

    print("Visualization complete!")
    return None

def create_visualization_from_pipeline(
    results,
    interferogram_name,
    prediction_path,
    output_path,
    is_wrapped=True,
    alpha_insar=0.7,
    alpha_prediction=0.5,
    fixed_extent=None,
    zoom_factor=0.0
):
    """
    Wrapper to create visualization from your pipeline

    Parameters:
    -----------
    results : list
        The results list from your pipeline
    interferogram_name : str
        Interferogram name (e.g., 'detrend_interf_deroule_finalx_10473_11475_ort_float')
    prediction_path : str
        Path to prediction TIFF
    output_path : str
        Output path
    """
    # Find the right element in results
    insar_data = find_interferogram_in_results(results, interferogram_name)

    if insar_data is None:
        raise ValueError(f"Interferogram '{interferogram_name}' not found in results")
    
    # Build the visualization
    return create_insar_visualization(
        insar_data_dict=insar_data,
        prediction_path=prediction_path,
        output_path=output_path,
        is_wrapped=is_wrapped,
        alpha_insar=alpha_insar,
        alpha_prediction=alpha_prediction,
        fixed_extent=fixed_extent,
        zoom_factor=zoom_factor
    )

def visualize_iou(
    iou_results,
    prediction_path,
    output_path,
    figsize=(20, 10),
    dpi=300,
    show_extended_metrics=True
):
    """
    Visualize masks and spatial metrics.

    Parameters:
    -----------
    iou_results : dict
        Results from calculate_spatial_metrics_fissures
    prediction_path : str
        Path to TIFF file (for extent)
    output_path : str
        Output path for the image
    show_extended_metrics : bool
        If True, display 6 subplots with more details
    """

    # Read extent
    with rasterio.open(prediction_path) as src:
        bounds = src.bounds
        extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]

    if show_extended_metrics:
        # Extended version with 2 rows of 3 subplots
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        axes = axes.flatten()

        # 1. Exact fissures (no buffer)
        axes[0].imshow(
            iou_results['fissure_mask_exact'],
            extent=extent,
            cmap='Reds',
            alpha=0.7,
            origin='upper'
        )
        axes[0].set_title('Ground truth fissures (exact)', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Easting (m)')
        axes[0].set_ylabel('Northing (m)')

        # 2. Buffered fissures
        axes[1].imshow(
            iou_results['fissure_mask'],
            extent=extent,
            cmap='Reds',
            alpha=0.7,
            origin='upper'
        )
        axes[1].set_title(f'Buffered fissures ({iou_results["buffer_distance_m"]:.0f}m)', 
                         fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Easting (m)')

        # 3. Predictions
        axes[2].imshow(
            iou_results['prediction_mask'],
            extent=extent,
            cmap='Blues',
            alpha=0.7,
            origin='upper'
        )
        axes[2].set_title('Predictions', fontsize=12, fontweight='bold')
        axes[2].set_xlabel('Easting (m)')

        # 4. Overlay intersection/union
        overlay = np.zeros_like(iou_results['union_mask'])
        overlay[iou_results['union_mask'] == 1] = 1  # Union only
        overlay[iou_results['intersection_mask'] == 1] = 2  # Intersection
        
        cmap_overlay = ListedColormap(['white', 'lightblue', 'green'])
        axes[3].imshow(
            overlay,
            extent=extent,
            cmap=cmap_overlay,
            alpha=0.7,
            origin='upper',
            vmin=0,
            vmax=2
        )

        # Title with multiple metrics
        iou_title = (f'IoU: {iou_results["iou"]:.4f} | '
                    f'Dice: {iou_results["dice_coefficient"]:.4f}\n'
                    f'Detection rate: {iou_results["detection_rate"]:.2%}')
        axes[3].set_title(iou_title, fontsize=12, fontweight='bold')
        axes[3].set_xlabel('Easting (m)')
        axes[3].set_ylabel('Northing (m)')

        # Legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='lightblue', label='Union only'),
            Patch(facecolor='green', label='Intersection')
        ]
        axes[3].legend(handles=legend_elements, loc='upper right', fontsize=10)

        # 5. False positives
        axes[4].imshow(
            iou_results['false_positive_mask'],
            extent=extent,
            cmap='Oranges',
            alpha=0.7,
            origin='upper'
        )
        fp_title = (f'False positives\n'
                   f'{iou_results["false_alarm_rate_per_km2"]:.1f} pixels/km²')
        axes[4].set_title(fp_title, fontsize=12, fontweight='bold')
        axes[4].set_xlabel('Easting (m)')

        # 6. Metrics summary table
        axes[5].axis('off')

        # Prepare metrics text
        metrics_text = [
            "=== SPATIAL METRICS SUMMARY ===\n",
            f"IoU: {iou_results['iou']:.4f}",
            f"Dice coefficient: {iou_results['dice_coefficient']:.4f}",
            f"Detection rate: {iou_results['detection_rate']:.2%} "
            f"({iou_results['detected_fissures']}/{iou_results['total_fissures']})",
            "",
            "=== DISTANCE METRICS ===",
            f"Mean dist. pred→fissure: {iou_results['mean_distance_pred_to_fissure_m']:.1f}m",
            f"Mean dist. fissure→pred: {iou_results['mean_distance_fissure_to_pred_m']:.1f}m",
            f"Hausdorff distance: {iou_results['hausdorff_distance_m']:.1f}m",
            "",
            "=== COMPONENTS ANALYSIS ===",
            f"Prediction components: {iou_results['num_prediction_components']}",
            f"Fissure components: {iou_results['num_fissure_components']}",
            f"Component precision: {iou_results['component_precision']:.2%}",
            "",
            "=== FALSE ALARMS ===",
            f"False positive pixels: {iou_results['false_positive_pixels']}",
            f"FA rate: {iou_results['false_alarm_rate_per_km2']:.1f} pixels/km²",
            f"Total area: {iou_results['total_area_km2']:.2f} km²"
        ]
        
        metrics_str = '\n'.join(metrics_text)
        axes[5].text(0.1, 0.95, metrics_str, 
                    transform=axes[5].transAxes,
                    fontsize=10,
                    verticalalignment='top',
                    fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    else:
        # Original version (3 subplots)
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # 1. Fissure mask
        axes[0].imshow(
            iou_results['fissure_mask'],
            extent=extent,
            cmap='Reds',
            alpha=0.7,
            origin='upper'
        )
        axes[0].set_title(f"Buffered fissures ({iou_results['buffer_distance_m']:.0f}m)", 
                         fontsize=13)
        axes[0].set_xlabel('Easting (m)')
        axes[0].set_ylabel('Northing (m)')

        # 2. Prediction mask
        axes[1].imshow(
            iou_results['prediction_mask'],
            extent=extent,
            cmap='Blues',
            alpha=0.7,
            origin='upper'
        )
        axes[1].set_title('Prediction', fontsize=13)
        axes[1].set_xlabel('Easting (m)')

        # 3. Overlay intersection/union
        overlay = np.zeros_like(iou_results['union_mask'])
        overlay[iou_results['union_mask'] == 1] = 1  # Union
        overlay[iou_results['intersection_mask'] == 1] = 2  # Intersection
        
        cmap = ListedColormap(['white', 'blue', 'red'])
        axes[2].imshow(
            overlay,
            extent=extent,
            cmap=cmap,
            alpha=0.7,
            origin='upper',
            vmin=0,
            vmax=2
        )

        # Title with IoU and detection rate
        title = f'IoU: {iou_results["iou"]:.4f} | Detection: {iou_results["detection_rate"]:.2%}'
        axes[2].set_title(title, fontsize=13)
        axes[2].set_xlabel('Easting (m)')

        # Legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='blue', label='Union'),
            Patch(facecolor='red', label='Intersection')
        ]
        axes[2].legend(handles=legend_elements, loc='upper right', fontsize=11)

    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Visualization saved: {output_path}")
    
    
def comparative_sat(metrics_collector, list_satellites, output_path):
    # 1. Figure for ROC curves

    fig1, ax1 = plt.subplots(figsize=(5, 4))

    for satellite in list_satellites:
        roc_data = metrics_collector.compute_mean_roc_curve(satellite)
        if roc_data is None:
            # No ROC for this satellite (CV skipped for all its blind tests)
            continue
        ax1.plot(
            roc_data['mean_fpr'],
            roc_data['mean_tpr'],
            label=f"{satellite} (AUC={roc_data['mean_auc']:.3f}±{roc_data['std_auc']:.3f})",
            lw=2
        )
    
    ax1.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
    ax1.set_xlabel('False Positive Rate', fontsize=13)
    ax1.set_ylabel('True Positive Rate', fontsize=13)
    #ax1.set_title('ROC Curves - All Satellites', fontsize=14)
    ax1.legend(loc='lower right')
    ax1.grid(alpha=0.3)
    
    plt.tight_layout()
    roc_output_path = output_path.replace('.pdf', '_roc.pdf')
    plt.savefig(roc_output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Figure for comparative metrics
    fig2, ax2 = plt.subplots(figsize=(6, 6))
    
    metrics_to_plot = ['f1', 'precision', 'recall', 'roc_auc']
    x_pos = np.arange(len(metrics_to_plot))
    width = 0.8 / len(list_satellites)
    
    for i, satellite in enumerate(list_satellites):
        sat_stats = metrics_collector.compute_satellite_statistics(satellite)
        # A satellite whose CV was skipped for all blind tests has no
        # classification metrics - plot 0 (with no error bar) for those.
        means = [sat_stats[m]['mean'] if m in sat_stats else 0 for m in metrics_to_plot]
        stds = [sat_stats[m]['std'] if m in sat_stats else 0 for m in metrics_to_plot]

        ax2.bar(
            x_pos + i * width,
            means,
            width,
            yerr=stds,
            label=satellite,
            alpha=0.8,
            capsize=5
        )
    
    ax2.set_xticks(x_pos + width * (len(list_satellites) - 1) / 2)
    ax2.set_xticklabels([m.upper() for m in metrics_to_plot])
    ax2.set_ylabel('Score', fontsize=13)
    #ax2.set_title('Metrics Comparison - All Satellites', fontsize=14)
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    ax2.set_ylim([0, 1.05])
    
    plt.tight_layout()
    metrics_output_path = output_path.replace('.pdf', '_metrics.pdf')
    plt.savefig(metrics_output_path, dpi=300, bbox_inches='tight')
    plt.close()