import warnings
import numpy as np
from scipy import ndimage
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import kurtosis

# np.corrcoef divides by each variable's stddev; a constant tile (flat/no-signal
# patch) has stddev=0, producing an expected NaN that is caught and replaced
# by 0 below (spatial autocorrelation features) - silence the noisy warning.
warnings.filterwarnings(
    'ignore', message='invalid value encountered in divide', category=RuntimeWarning
)

## List of functions for preprocessing
# filter_data
# prepare_for_cv
# extract_features
# compute_spatial_features_optimized

def filter_data(
    meta,
    idx,
    levels,
    display_cols=None,
    verbose=0,
    random_state=42,
):
    """
    Filter data using hierarchical grouping levels.

    Parameters
    ----------
    meta : pd.DataFrame
        Metadata dataframe.
    idx : array-like
        Indices to filter.
    levels : list[list[str]]
        Grouping levels.
        Examples:
            []                                  # no filtering
            [['date', 'image_group']]          # 1 level
            [['date', 'image_group'], ['date']]# 2 levels
    display_cols : list[str], optional
        Columns to display when verbose > 0.
    verbose : int
        Verbosity level.
    random_state : int
        Random seed.

    Returns
    -------
    list
        Filtered indices.
    """

    # ---------- No filtering ----------
    if levels is None or len(levels) == 0:
        if verbose >= 1:
            print("- No filtering applied")
        return list(idx)

    # ---------- Sanity checks ----------
    if not all(isinstance(level, (list, tuple)) and len(level) > 0 for level in levels):
        raise ValueError("Each element of `levels` must be a non-empty list of column names")

    meta_sel = meta.loc[idx]

    # ---------- Display columns ----------
    if display_cols is None:
        display_cols = list({col for level in levels for col in level})

    if verbose >= 1:
        print("- Initial data")
        print(idx)
        print(meta_sel[display_cols])

    current = meta_sel

    # ---------- Apply filtering levels ----------
    for i, group_cols in enumerate(levels, start=1):
        current = (
            current
            .groupby(group_cols, group_keys=False)
            .sample(n=1, random_state=random_state)
        )

        idx_current = current.index.to_numpy()

        if verbose >= 1:
            print(f"- Filtering level {i}: {group_cols}")
            print(idx_current)
            print(meta.loc[idx_current, display_cols])

    return list(current.index)

def prepare_for_cv(dataset, verbose=0):
    """Prepares the dataset for cross-validation"""
    df = dataset.copy()
    
    
    X_wrapped_central = np.stack(df['wrapped_tile_central'].values)
    X_unwrapped_central = np.stack(df['unwrapped_tile_central'].values)
    X_wrapped_context = np.stack(df['wrapped_tile_context'].values)
    X_unwrapped_context = np.stack(df['unwrapped_tile_context'].values)

    # Coherence layer (backward-compatible: None if columns absent)
    if 'coh_tile_central' in df.columns:
        X_coh_central = np.stack(df['coh_tile_central'].values)
        X_coh_context = np.stack(df['coh_tile_context'].values)
    else:
        X_coh_central, X_coh_context = None, None

    y = df['has_fissure'].values
    groups = df['image_idx'].values
    
    if verbose >= 1:
        print(f"  Shape X_wrapped_central: {X_wrapped_central.shape}")
        print(f"  Shape X_unwrapped_central: {X_unwrapped_central.shape}")
        print(f"  Shape X_wrapped_context: {X_wrapped_context.shape}")
        print(f"  Shape X_unwrapped_context: {X_unwrapped_context.shape}")
        if X_coh_context is not None:
            print(f"  Shape X_coh_central: {X_coh_central.shape}")
            print(f"  Shape X_coh_context: {X_coh_context.shape}")
        print(f"  Shape y: {y.shape}")
        print(f"  Number of images: {len(np.unique(groups))}")

    return {
        "X_wrapped_central": X_wrapped_central, 
        "X_unwrapped_central": X_unwrapped_central, 
        "X_wrapped_context": X_wrapped_context, 
        "X_unwrapped_context": X_unwrapped_context, 
        "X_coh_central": X_coh_central,
        "X_coh_context": X_coh_context,
        "y": y, 
        "groups": groups, 
        "df": df
    }


def compute_coherence_noise_features(tile, verbose=0):
    """
    Extract ONLY 2 noise characterization features from coherence tile.
    
    Coherence is [0, 1] and acts as noise metric - we just want to characterize
    the overall noise level, not structure.
    
    Args:
        tile: 2D coherence array [0, 1]
        verbose: ignored (for API compatibility)
    
    Returns:
        dict with 2 features:
            - coh_noise_level: mean coherence (lower = noisier data)
            - coh_noise_variability: std of coherence (higher = more noisy patches)
    """
    features = {}
    
    # Mean coherence: indicates data quality globally (lower = noisier)
    features['coh_noise_level'] = np.mean(tile)
    
    # Spatial variability of coherence: indicates patchy noise (higher = more variable quality)
    features['coh_noise_variability'] = np.std(tile)
    
    # Decorrelation severity (Typical InSAR threshold: 0.3)
    features['coh_low_fraction']  = np.sum(tile < 0.3) / tile.size
    features['coh_high_fraction'] = np.sum(tile > 0.7) / tile.size
        
    # --- Spatial structure ---
    # Distinguishes a large contiguous patch (lava) from scattered salt-and-pepper noise,
    # which std alone cannot do.
    ac = np.corrcoef(tile[:, :-1].flatten(), tile[:, 1:].flatten())[0, 1]
    features['coh_spatial_autocorr'] = ac if not np.isnan(ac) else 0
    
    return features

def extract_features(X, prefix='', is_wrapped=False, verbose=True, n_jobs=-1):
    """
    Feature extraction with parallelization, preserving data order.

    Args:
        X: array (n_samples, height, width)
        prefix: prefix for feature columns
        is_wrapped: True=wrapped phase, False=unwrapped, 'coh'=coherence (noise only)
        verbose: print progress
        n_jobs: parallel jobs
    """
    n_samples = X.shape[0]
    
    if verbose:
        data_type = "wrapped phase" if is_wrapped is True else ("unwrapped deformation" if is_wrapped is False else "coherence (noise only)")
        print(f"\nFeature extraction for {n_samples} tiles ({data_type})...")

    def process_sample(i):
        if is_wrapped == 'coh':
            # Coherence: only 2 noise features
            features = compute_coherence_noise_features(X[i])
        else:
            # Wrapped or unwrapped: full features
            features = compute_spatial_features_optimized(X[i], is_wrapped=is_wrapped)
        
        if prefix:
            features = {f"{prefix}_{k}": v for k, v in features.items()}
        return features

    results = Parallel(n_jobs=n_jobs)(
        delayed(process_sample)(i) for i in range(n_samples)
    )
    
    df_features = pd.DataFrame(results)
    feature_names = df_features.columns.tolist()
    X_features = df_features.values

    if verbose:
        print(f"  Extraction complete: {X_features.shape[1]} features")

    return X_features, feature_names

def compute_spatial_features_optimized(tile, is_wrapped=False):
    """
    Extract optimized spatial features from InSAR tiles.
    
    Features are organized into four main categories:
    [I]   GLOBAL STATISTICS - Overall tile properties (7 features)
    [II]  DIRECTIONAL ANALYSIS - Oriented gradient/slope patterns (11 features unwrapped only)
    [III] SPATIAL ORGANIZATION - 2D structure and texture (6 features unwrapped, 4 wrapped)
    [IV]  PHASE-SPECIFIC - Wrapped phase discontinuities (4 features wrapped only)
    
    Args:
        tile: 2D array (height, width) - InSAR data
        is_wrapped: bool - True for wrapped phase [-π,π], False for unwrapped
    
    Returns:
        features: dict - Extracted features
        
    """
    
    features = {}
    
    # =========================================================================
    # [I] GLOBAL STATISTICS - Distribution descriptors
    # =========================================================================
    # Applicable to: BOTH wrapped and unwrapped
    # Purpose: Characterize overall signal distribution
    
    if is_wrapped:
        # CIRCULAR STATISTICS: wrapped phase lives on a circle,
        # arithmetic mean/std are biased (e.g., phase symmetric
        # around 0 -> arithmetic mean ~0 regardless of amplitude).
        z = np.exp(1j * tile)
        R = np.abs(np.mean(z))                       # resultant length [0, 1]
        features['global_mean'] = np.angle(np.mean(z))          # circular mean [-π, π]
        features['global_std']  = np.sqrt(-2 * np.log(R + 1e-8))  # circular standard deviation
    else:
        features['global_mean'] = np.mean(tile)
        features['global_std']  = np.std(tile)

    features['global_range'] = np.ptp(tile)  # peak-to-peak (max-min)
    
    # # Signal-to-Noise Ratio
    # signal = np.abs(np.mean(tile))
    # noise = np.std(tile - ndimage.gaussian_filter(tile, sigma=1))
    # features['global_snr'] = signal / (noise + 1e-8)
    
    # Gradient magnitude (global property)
    grad_y, grad_x = np.gradient(tile)
    gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
    features['global_gradient_mean'] = np.mean(gradient_magnitude)
    features['global_gradient_std'] = np.std(gradient_magnitude)
    
    
    # =========================================================================
    # [II] DIRECTIONAL ANALYSIS - Oriented patterns
    # =========================================================================
    # Applicable to: UNWRAPPED only (requires physical meaning of gradients)
    # Purpose: Detect linear features and preferential orientations
    
    if not is_wrapped:
        
        # --- Directional Variations (4 features) ---
        # Measure gradient strength along principal axes
        diff_h = np.diff(tile, axis=1)  # Horizontal (→)
        diff_v = np.diff(tile, axis=0)  # Vertical (↓)
        
        features['directional_var_horizontal_std'] = np.std(diff_h)
        features['directional_var_vertical_std'] = np.std(diff_v)
        
        # --- Directional Slopes (3 features) ---
        # Detect systematic displacement trends (e.g., tilting deformation)
        h, w = tile.shape
        x = np.arange(w)
        y = np.arange(h)
        
        features['directional_slope_horizontal'] = np.polyfit(x, tile.mean(axis=0), 1)[0]
        features['directional_slope_vertical'] = np.polyfit(y, tile.mean(axis=1), 1)[0]

        # --- Sign Changes (2 features) ---
        # Detect displacement inversions (e.g., opening vs closing)
        sign_h = np.sign(tile)
        features['directional_sign_changes_horizontal'] = (
            np.sum(np.diff(sign_h, axis=1) != 0) / (tile.shape[0] * (tile.shape[1] - 1))
        )
        features['directional_sign_changes_vertical'] = (
            np.sum(np.diff(sign_h, axis=0) != 0) / ((tile.shape[0] - 1) * tile.shape[1])
        )

        # --- Anisotropy Ratio (1 feature) ---
        # Quantify preferential orientation strength (fissures are linear → high anisotropy)
        std_h = features['directional_var_horizontal_std']
        std_v = features['directional_var_vertical_std']
        features['directional_anisotropy_ratio'] = std_h / (std_v + 1e-8)
        
        # --- Directional Kurtosis (1 feature) ---
        # Detect sharp vs smooth gradients (fissures → high kurtosis = outliers)
        # Only keep one direction (horizontal is often most discriminative for fissures)
        features['directional_kurtosis_horizontal'] = kurtosis(diff_h.flatten(), fisher=False)
        features['directional_kurtosis_vertical'] = kurtosis(diff_v.flatten(), fisher=False)
    
    # =========================================================================
    # [III] SPATIAL ORGANIZATION - 2D structure and texture
    # =========================================================================
    # Applicable to: BOTH (but different features for wrapped vs unwrapped)
    # Purpose: Capture spatial patterns, symmetry, and local correlation
    
    if not is_wrapped:
        # --- Spatial Asymmetry (2 features) ---
        # Detect off-center deformation patterns
        h, w = tile.shape
        mid_col = w // 2
        mid_row = h // 2
        
        features['spatial_asymmetry_left_right'] = np.abs(
            np.mean(tile[:, :mid_col]) - np.mean(tile[:, mid_col:])
        )
        features['spatial_asymmetry_top_bottom'] = np.abs(
            np.mean(tile[:mid_row, :]) - np.mean(tile[mid_row:, :])
        )
        
        # --- Spatial Autocorrelation (2 features) ---
        # Measure local smoothness and continuity
        autocorr_h = np.corrcoef(tile[:, :-1].flatten(), tile[:, 1:].flatten())[0, 1]
        autocorr_v = np.corrcoef(tile[:-1, :].flatten(), tile[1:, :].flatten())[0, 1]
        
        features['spatial_autocorr_horizontal'] = autocorr_h if not np.isnan(autocorr_h) else 0
        features['spatial_autocorr_vertical'] = autocorr_v if not np.isnan(autocorr_v) else 0
        
    
    else:  # is_wrapped
        
        # --- Texture (1 feature) ---
        # Local phase roughness
        local_std_3x3 = ndimage.generic_filter(tile, np.std, size=3)
        features['spatial_texture_local_std'] = np.mean(local_std_3x3)
        
        # --- Edge Detection (1 feature) ---
        # Sharp boundaries in wrapped phase
        sobel_h = ndimage.sobel(tile, axis=1)
        sobel_v = ndimage.sobel(tile, axis=0)
        sobel_magnitude = np.sqrt(sobel_h**2 + sobel_v**2)
        features['spatial_edge_density'] = (
            np.sum(sobel_magnitude > np.percentile(sobel_magnitude, 90)) / tile.size
        )
    
    # =========================================================================
    # [IV] PHASE-SPECIFIC - Wrapped phase discontinuities
    # =========================================================================
    # Applicable to: WRAPPED only
    # Purpose: Detect 2π ambiguities and cyclic patterns
    
    if is_wrapped:
        
        # --- Phase Jumps (2 features) ---
        # Count and density of 2π discontinuities
        diff_h = np.diff(tile, axis=1)
        diff_v = np.diff(tile, axis=0)
        
        phase_jump_count = np.sum(np.abs(diff_h) > np.pi) + np.sum(np.abs(diff_v) > np.pi)
        features['phase_jump_density'] = phase_jump_count / tile.size
        
        # --- Fringe Density (2 features) ---
        # Measure spatial frequency of phase cycles
        grad_y, grad_x = np.gradient(tile)
        phase_gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        features['phase_fringe_density'] = (
            np.sum(phase_gradient_magnitude > np.pi * 0.5) / tile.size
        )
    
    return features