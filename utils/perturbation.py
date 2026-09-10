"""
Phase Unwrapping Error Perturbation for RF Blind Test
======================================================

Evaluates model robustness to phase unwrapping errors.

Strategy: apply a CONSTANT and UNIFORM phase jump to the entire
unwrapped blind test map (simulates a true global unwrapping error, not a
tile-localized artifact), then re-run inference on the full blind test to
measure spatial degradation of performance.
"""

import numpy as np


def phase_jump_to_cm(jump_lambda, wavelength_m):
    """
    Converts a jump expressed as a fraction of the radar wavelength into the
    equivalent line-of-sight displacement, in cm.

    The jump is added directly as a fraction of the FULL wavelength:
        displacement_cm = jump_lambda * (wavelength_m * 100)
    so jump_lambda=0.5 adds lambda/2 and jump_lambda=1.0 adds lambda.
    In InSAR terms lambda/2 of LOS displacement equals one 2*pi fringe, so
    these correspond to 1-fringe and 2-fringe unwrapping errors respectively.

    Args:
        jump_lambda: amplitude as a fraction of lambda (0.5 = λ/2, 1.0 = λ)
        wavelength_m: radar wavelength in meters (satellite-specific)

    Returns:
        displacement in cm
    """
    wavelength_cm = wavelength_m * 100.0
    return jump_lambda * wavelength_cm


def perturb_full_map(ds_blind, jump_lambda, wavelength_m, sign=1):
    """
    Applies a CONSTANT and UNIFORM phase jump to the entire unwrapped map.

    Equivalent to adding the jump to the full image before tiling:
    since the jump is a spatial constant, adding it to the image then tiling
    is the same as adding it directly to each already-extracted tile.
    ALL tiles (central + context) receive exactly the same jump,
    like a true global unwrapping error.

    IMPORTANT: the unwrapped layer is stored in cm of LOS displacement, not
    radians - the jump amplitude must be converted using the actual radar
    wavelength of the satellite (see phase_jump_to_cm), otherwise a fixed
    jump would apply the same displacement to every satellite regardless of
    its real wavelength (X-band ~3cm vs L-band ~24cm, an order of magnitude
    apart).

    Args:
        ds_blind: dict from prepare_for_cv (contains X_unwrapped_central/context)
        jump_lambda: amplitude in lambda (0.5 = λ/2, 1.0 = λ)
        wavelength_m: radar wavelength in meters for this interferogram's
            satellite (e.g. insar_data_dict['meta']['lambda'])
        sign: +1 or -1, direction of phase jump

    Returns:
        ds_perturbed: copy of ds_blind with unwrapped uniformly shifted
    """
    ds_perturbed = dict(ds_blind)  # shallow copy
    jump_cm = phase_jump_to_cm(jump_lambda, wavelength_m) * sign

    ds_perturbed['X_unwrapped_central'] = ds_blind['X_unwrapped_central'] + jump_cm
    ds_perturbed['X_unwrapped_context'] = ds_blind['X_unwrapped_context'] + jump_cm

    return ds_perturbed


def select_random_subset(n_tiles, fraction=1.0, random_state=42):
    """
    Randomly selects a fraction of tiles for inference/visualization.

    Args:
        n_tiles: total number of tiles
        fraction: fraction of tiles to keep (1.0 = 100%, full coverage)
        random_state: seed (same seed → same subsample at all intensity
                       levels for consistent spatial comparison)

    Returns:
        subset_mask: array (n_tiles,) bool
    """
    rng = np.random.RandomState(random_state)
    n_target = int(fraction * n_tiles)
    idx = rng.choice(n_tiles, size=n_target, replace=False)
    subset_mask = np.zeros(n_tiles, dtype=bool)
    subset_mask[idx] = True
    return subset_mask


def valid_tile_mask(ds):
    """
    Marks tiles that contain no NaN in any layer (wrapped/unwrapped/coh,
    central+context). Patches outside the actual InSAR footprint (outside
    the study zone) are NaN and should be excluded from inference/
    visualization rather than fed to the model.

    Args:
        ds: dict from prepare_for_cv (X_wrapped_central, X_unwrapped_central,
            X_wrapped_context, X_unwrapped_context, X_coh_central,
            X_coh_context - any of the coh ones may be None)

    Returns:
        mask: array (n_tiles,) bool, True = tile is valid (no NaN)
    """
    keys = [
        'X_wrapped_central', 'X_unwrapped_central',
        'X_wrapped_context', 'X_unwrapped_context',
        'X_coh_central', 'X_coh_context',
    ]
    mask = None
    for key in keys:
        arr = ds.get(key)
        if arr is None:
            continue
        has_nan = np.isnan(arr).reshape(arr.shape[0], -1).any(axis=1)
        mask = ~has_nan if mask is None else (mask & ~has_nan)
    return mask


def subset_ds(ds, mask):
    """
    Applies a boolean mask to all entries of a dict from prepare_for_cv.

    Args:
        ds: dict with arrays/DataFrame of same length (X_*, y, groups, df)
        mask: array (n_tiles,) bool

    Returns:
        filtered dict (same keys, subset of rows)
    """
    out = {}
    for key, value in ds.items():
        if value is None:
            out[key] = None
        elif key == 'df':
            out[key] = value.iloc[mask].reset_index(drop=True)
        else:
            out[key] = value[mask]
    return out


# Amplitude (in lambda) -> readable name, used for filenames/labels
_LEVEL_NAMES = {
    0.0: 'Clean',
    0.5: 'Medium',
    1.0: 'Strong',
}


def make_perturbation_levels(jump_lambdas=(0.5, 1.0), fraction=0.3):
    """
    Generates a list of perturbation configs with increasing intensity.

    The name/label of each level is determined by the amplitude (jump_lambda)
    itself, not by its position in the list - so it stays correct
    even if some amplitudes (e.g., the 'Clean' level at 0.0) are omitted.

    Args:
        jump_lambdas: jump amplitudes to test (in lambda), applied to
            entire unwrapped map
        fraction: fraction of tiles sampled for inference
            (same at all levels)

    Returns:
        list of dicts {name, jump_lambda, fraction, level, label}
    """
    levels = []

    for i, jl in enumerate(jump_lambdas):
        name = _LEVEL_NAMES.get(jl, f'Level{i}')
        lam_str = 'none' if jl == 0 else f'{jl:.2f}*lambda' if jl not in (0.5, 1.0) else {
            0.5: 'lambda/2', 1.0: 'lambda'
        }[jl]

        levels.append({
            'name': name,
            'jump_lambda': jl,
            'fraction': fraction,
            'level': i,
            'label': f'{name} ({lam_str})',
        })

    return levels


if __name__ == "__main__":
    # Quick test
    print("=" * 70)
    print("TEST PERTURBATION MODULE")
    print("=" * 70)

    np.random.seed(0)
    n_tiles = 100
    ds_blind = {
        'X_unwrapped_central': np.random.uniform(-3, 3, (n_tiles, 9, 9)).astype(np.float32),
        'X_unwrapped_context': np.random.uniform(-3, 3, (n_tiles, 27, 27)).astype(np.float32),
        'X_wrapped_central': np.random.uniform(-np.pi, np.pi, (n_tiles, 9, 9)).astype(np.float32),
        'y': np.random.randint(0, 2, n_tiles),
        'groups': np.arange(n_tiles),
    }

    # Test global perturbation (example: C-band, wavelength ~5.55 cm -> λ/2 ~2.77 cm)
    wavelength_m = 0.0555
    expected_cm = phase_jump_to_cm(0.5, wavelength_m)
    ds_pert = perturb_full_map(ds_blind, jump_lambda=0.5, wavelength_m=wavelength_m)
    diff = np.abs(ds_pert['X_unwrapped_central'] - ds_blind['X_unwrapped_central'])
    print(f"\n[perturb_full_map] Expected uniform diff: {expected_cm:.3f} cm "
          f"(λ/2 @ {wavelength_m*100:.2f} cm) - measured: {diff.mean():.3f} cm (std={diff.std():.3f})")

    # Test subsampling
    mask = select_random_subset(n_tiles, fraction=0.3, random_state=42)
    print(f"\n[select_random_subset] {mask.sum()}/{n_tiles} tiles sampled")

    ds_sub = subset_ds(ds_pert, mask)
    print(f"[subset_ds] Shape after filtering: {ds_sub['X_unwrapped_central'].shape}")

    # Test levels
    levels = make_perturbation_levels(jump_lambdas=(0.5, 1.0))
    print(f"\n[Levels] {len(levels)} perturbation levels:")
    for lv in levels:
        print(f"    {lv['level']}: {lv['label']}")

    print("\nModule OK")
