"""
Phase Unwrapping Error Perturbation for RF Blind Test
======================================================

Répond à la critique reviewer sur la robustesse aux erreurs de phase unwrapping.

Stratégie: perturber les tuiles unwrapped du blind test en ajoutant des sauts
de phase localisés (clusters), puis mesurer la dégradation des performances.

Deux niveaux de perturbation possibles:
  A) TILE-LEVEL: perturbe chaque tuile indépendamment (rapide, moins réaliste)
  B) IMAGE-LEVEL: reconstruit l'image, ajoute clusters, re-extrait tuiles (réaliste)

Ce module implémente les deux. Pour répondre au reviewer, IMAGE-LEVEL est
recommandé car les erreurs de unwrapping sont spatialement corrélées.
"""

import numpy as np
from scipy import ndimage


# ============================================================================
# NIVEAU A: PERTURBATION TUILE PAR TUILE (simple)
# ============================================================================

def perturb_tiles_random_fraction(X_unwrap, fraction=0.3, jump_lambda=0.5,
                                   coh_tiles=None, coh_threshold=None,
                                   random_state=42):
    """
    Perturbe une fraction des tuiles unwrapped avec un saut de phase constant.

    Args:
        X_unwrap: array (n_tiles, H, W) — tuiles unwrapped
        fraction: fraction de tuiles à perturber (0.3 = 30%)
        jump_lambda: amplitude du saut en unités de lambda (0.5 = λ/2 = π rad)
        coh_tiles: array (n_tiles, H, W) — tuiles de cohérence (optionnel)
        coh_threshold: si fourni, perturbe en priorité les tuiles à faible cohérence
        random_state: seed

    Returns:
        X_perturbed: array (n_tiles, H, W) — tuiles perturbées
        perturbed_mask: array (n_tiles,) bool — quelles tuiles ont été perturbées
    """
    rng = np.random.RandomState(random_state)
    X_perturbed = X_unwrap.copy()
    n_tiles = X_unwrap.shape[0]

    jump_rad = np.pi * 2 * jump_lambda  # λ → 2π, donc λ/2 → π

    # Décider quelles tuiles perturber
    if coh_tiles is not None and coh_threshold is not None:
        # Prioriser les tuiles à faible cohérence (réaliste)
        mean_coh_per_tile = coh_tiles.reshape(n_tiles, -1).mean(axis=1)
        low_coh_mask = mean_coh_per_tile < coh_threshold

        # Compléter avec des tuiles aléatoires pour atteindre la fraction cible
        n_target = int(fraction * n_tiles)
        perturbed_mask = low_coh_mask.copy()
        n_already = perturbed_mask.sum()

        if n_already < n_target:
            # Ajouter des tuiles aléatoires parmi celles à forte cohérence
            candidates = np.where(~low_coh_mask)[0]
            n_add = min(n_target - n_already, len(candidates))
            add_idx = rng.choice(candidates, size=n_add, replace=False)
            perturbed_mask[add_idx] = True
    else:
        # Sélection purement aléatoire
        n_target = int(fraction * n_tiles)
        perturbed_idx = rng.choice(n_tiles, size=n_target, replace=False)
        perturbed_mask = np.zeros(n_tiles, dtype=bool)
        perturbed_mask[perturbed_idx] = True

    # Appliquer le saut (signe aléatoire par tuile)
    for i in np.where(perturbed_mask)[0]:
        sign = rng.choice([-1, 1])
        X_perturbed[i] += jump_rad * sign

    return X_perturbed, perturbed_mask


# ============================================================================
# SÉLECTION DE TUILES PAR CLUSTERS SPATIAUX
# ============================================================================

def select_tiles_spatial_clusters(tile_positions, fraction=0.3, n_clusters=2,
                                   random_state=42):
    """
    Sélectionne des tuiles regroupées en clusters spatiaux (zones contiguës).

    Contrairement à un tirage aléatoire (tuiles dispersées), cette fonction
    choisit quelques centres puis agrège les tuiles les plus proches autour de
    chaque centre — simule des zones d'erreur d'unwrapping contiguës (coulées de
    lave à basse cohérence, franges mal déroulées).

    Args:
        tile_positions: array (n_tiles, 2) — coordonnées (x, y) de chaque tuile
        fraction: fraction totale de tuiles à sélectionner
        n_clusters: nombre de zones d'erreur distinctes
        random_state: seed

    Returns:
        selected_mask: array (n_tiles,) bool — tuiles sélectionnées
    """
    rng = np.random.RandomState(random_state)
    n_tiles = len(tile_positions)
    n_target = int(fraction * n_tiles)

    if n_target == 0:
        return np.zeros(n_tiles, dtype=bool)

    # Répartir le budget de tuiles entre les clusters
    per_cluster = np.full(n_clusters, n_target // n_clusters)
    per_cluster[:n_target % n_clusters] += 1  # distribuer le reste

    selected_mask = np.zeros(n_tiles, dtype=bool)
    available = np.ones(n_tiles, dtype=bool)  # tuiles encore disponibles

    for c in range(n_clusters):
        if per_cluster[c] == 0 or not available.any():
            continue

        # Choisir un centre parmi les tuiles encore disponibles
        candidates = np.where(available)[0]
        center_idx = rng.choice(candidates)
        center_pos = tile_positions[center_idx]

        # Distances de toutes les tuiles disponibles à ce centre
        dists = np.full(n_tiles, np.inf)
        dists[available] = np.sqrt(
            ((tile_positions[available] - center_pos) ** 2).sum(axis=1)
        )

        # Prendre les k tuiles les plus proches du centre
        k = min(per_cluster[c], available.sum())
        nearest = np.argsort(dists)[:k]

        selected_mask[nearest] = True
        available[nearest] = False  # ne pas réutiliser dans un autre cluster

    return selected_mask


def extract_tile_positions(ds_test):
    """
    Extrait les positions (x, y) de chaque tuile depuis son transform.

    Args:
        ds_test: DataFrame avec colonne 'transform_tiles_central' (Affine ou tuple)

    Returns:
        positions: array (n_tiles, 2) — (x_min, y_max) de chaque tuile
    """
    transforms = ds_test['transform_tiles_central'].values
    positions = []
    for tr in transforms:
        if isinstance(tr, (list, tuple)):
            x, y = tr[2], tr[5]
        else:  # Affine
            x, y = tr.c, tr.f
        positions.append((x, y))
    return np.array(positions)




def perturb_tiles_with_clusters(X_unwrap, fraction=0.3, jump_lambda=0.5,
                                 cluster_radius_frac=0.4, random_state=42):
    """
    Perturbe une fraction des tuiles en ajoutant un cluster localisé DANS la tuile.

    Contrairement à perturb_tiles_random_fraction (saut sur toute la tuile),
    ici on ajoute un blob circulaire à l'intérieur de la tuile — simule une
    erreur de unwrapping qui ne couvre qu'une partie du patch.

    Args:
        X_unwrap: array (n_tiles, H, W)
        fraction: fraction de tuiles perturbées
        jump_lambda: amplitude en lambda (0.5 = λ/2)
        cluster_radius_frac: rayon du cluster en fraction de la taille tuile
        random_state: seed

    Returns:
        X_perturbed, perturbed_mask
    """
    rng = np.random.RandomState(random_state)
    X_perturbed = X_unwrap.copy()
    n_tiles, H, W = X_unwrap.shape

    jump_rad = np.pi * 2 * jump_lambda

    n_target = int(fraction * n_tiles)
    perturbed_idx = rng.choice(n_tiles, size=n_target, replace=False)
    perturbed_mask = np.zeros(n_tiles, dtype=bool)
    perturbed_mask[perturbed_idx] = True

    max_radius = int(min(H, W) * cluster_radius_frac)

    for i in perturbed_idx:
        # Centre aléatoire dans la tuile
        cy = rng.randint(max_radius, H - max_radius) if H > 2*max_radius else H//2
        cx = rng.randint(max_radius, W - max_radius) if W > 2*max_radius else W//2
        radius = rng.randint(max(2, max_radius//2), max_radius + 1)

        y_coords, x_coords = np.ogrid[:H, :W]
        cluster_mask = (x_coords - cx)**2 + (y_coords - cy)**2 <= radius**2

        sign = rng.choice([-1, 1])
        X_perturbed[i][cluster_mask] += jump_rad * sign

    return X_perturbed, perturbed_mask


# ============================================================================
# NIVEAU B+: PERTURBATION PROGRESSIVE (pour analyse de dose-réponse)
# ============================================================================

def make_perturbation_levels(jump_lambdas=(0.0, 0.25, 0.5, 1.0),
                             fraction=0.3):
    """
    Génère une liste de configs de perturbation à intensité croissante.

    IMPORTANT: un seul paramètre varie — l'intensité du saut (jump_lambda).
    La fraction de tuiles perturbées est FIXE (méthodologiquement plus propre:
    on isole l'effet de l'amplitude de l'erreur, pas de son étendue).

    Args:
        jump_lambdas: amplitudes de saut à tester (en lambda)
        fraction: fraction FIXE de tuiles perturbées (identique à tous les niveaux,
                  sauf le niveau clean qui est toujours 0)

    Returns:
        list de dicts {name, jump_lambda, fraction, level, label}
    """
    levels = []
    labels = ['Clean', 'Weak', 'Medium', 'Strong', 'Severe', 'Extreme']

    for i, jl in enumerate(jump_lambdas):
        name = labels[i] if i < len(labels) else f'Level{i}'

        # Le niveau clean (jl=0) n'a aucune tuile perturbée; les autres
        # partagent la même fraction fixe.
        fr = 0.0 if jl == 0 else fraction

        # Description lambda lisible
        if jl == 0:
            lam_str = 'none'
        elif jl == 0.25:
            lam_str = 'lambda/4'
        elif jl == 0.5:
            lam_str = 'lambda/2'
        elif jl == 1.0:
            lam_str = 'lambda'
        else:
            lam_str = f'{jl:.2f}*lambda'

        levels.append({
            'name': name,
            'jump_lambda': jl,
            'fraction': fr,
            'level': i,
            'label': f'{name} ({lam_str})',
        })

    return levels


# ============================================================================
# HELPER: appliquer une perturbation aux tuiles d'un ds_blind
# ============================================================================

def perturb_ds_blind(ds_blind, jump_lambda=0.5, fraction=0.3,
                     selection_mode='clusters', tile_positions=None,
                     n_clusters=2, random_state=42, verbose=1):
    """
    Applique une perturbation aux tuiles UNWRAPPED d'un ds_blind (central + context).

    IMPORTANT: ne perturbe QUE les couches unwrapped (pas wrapped, pas coherence),
    conformément à la demande du reviewer (les erreurs de unwrapping n'affectent
    que la phase déroulée).

    Args:
        ds_blind: dict issu de prepare_for_cv (contient X_unwrapped_central/context)
        jump_lambda: amplitude en lambda (0.5 = λ/2)
        fraction: fraction de tuiles perturbées
        selection_mode: 'clusters' (zones contiguës, réaliste) ou
                        'random' (tuiles dispersées aléatoirement)
        tile_positions: array (n_tiles, 2) — positions (x, y), requis pour 'clusters'
        n_clusters: nombre de zones d'erreur contiguës (mode 'clusters')
        random_state: seed
        verbose: verbosité

    Returns:
        ds_blind_perturbed: copie de ds_blind avec unwrapped perturbé
        info: dict avec stats de perturbation
    """
    ds_perturbed = dict(ds_blind)  # shallow copy

    n_tiles = ds_blind['X_unwrapped_central'].shape[0]
    jump_rad = np.pi * 2 * jump_lambda  # λ → 2π
    rng = np.random.RandomState(random_state)

    # 1. Sélectionner QUELLES tuiles perturber (mêmes tuiles pour central + context)
    use_clusters = (selection_mode == 'clusters' and tile_positions is not None)

    if use_clusters:
        selected_mask = select_tiles_spatial_clusters(
            tile_positions, fraction=fraction, n_clusters=n_clusters,
            random_state=random_state
        )
        selection_type = f"{n_clusters} clusters spatiaux"
    else:
        # Tirage aléatoire dispersé (mode 'random', ou fallback si positions absentes)
        n_target = int(fraction * n_tiles)
        idx = rng.choice(n_tiles, size=n_target, replace=False)
        selected_mask = np.zeros(n_tiles, dtype=bool)
        selected_mask[idx] = True
        if selection_mode == 'clusters':
            selection_type = "aléatoire dispersé (positions absentes)"
        else:
            selection_type = "aléatoire dispersé"

    # 2. Appliquer un saut de phase constant sur les tuiles sélectionnées
    #    (saut homogène par tuile: toute la tuile appartient à la zone d'erreur)
    Xc = ds_blind['X_unwrapped_central'].copy()
    Xk = ds_blind['X_unwrapped_context'].copy()

    for i in np.where(selected_mask)[0]:
        sign = rng.choice([-1, 1])
        Xc[i] += jump_rad * sign
        Xk[i] += jump_rad * sign

    ds_perturbed['X_unwrapped_central'] = Xc
    ds_perturbed['X_unwrapped_context'] = Xk

    info = {
        'jump_lambda': jump_lambda,
        'fraction': fraction,
        'selection_type': selection_type,
        'n_tiles': n_tiles,
        'n_perturbed': int(selected_mask.sum()),
        'selected_mask': selected_mask,
    }

    if verbose >= 1:
        print(f"    Perturbation λ×{jump_lambda} [{selection_type}]: "
              f"{info['n_perturbed']}/{n_tiles} tuiles perturbées")

    return ds_perturbed, info


if __name__ == "__main__":
    # Test rapide
    print("="*70)
    print("TEST PERTURBATION MODULE")
    print("="*70)

    np.random.seed(0)
    n_tiles = 100
    X_unwrap = np.random.uniform(-3, 3, (n_tiles, 27, 27)).astype(np.float32)
    coh = np.random.uniform(0, 1, (n_tiles, 27, 27)).astype(np.float32)

    # Test niveau A
    Xp, mask = perturb_tiles_random_fraction(X_unwrap, fraction=0.3, jump_lambda=0.5)
    print(f"\n[A] Full-tile: {mask.sum()}/{n_tiles} tuiles perturbées")
    print(f"    Diff moyenne sur tuiles perturbées: {np.abs(Xp[mask]-X_unwrap[mask]).mean():.3f} rad")

    # Test niveau B
    Xp2, mask2 = perturb_tiles_with_clusters(X_unwrap, fraction=0.3, jump_lambda=0.5)
    print(f"\n[B] Cluster: {mask2.sum()}/{n_tiles} tuiles perturbées")
    affected = np.abs(Xp2 - X_unwrap) > 0.1
    print(f"    Pixels affectés (tuiles perturbées): "
          f"{affected[mask2].mean()*100:.1f}% de chaque tuile")

    # Test niveau ciblé cohérence
    Xp3, mask3 = perturb_tiles_random_fraction(
        X_unwrap, fraction=0.3, jump_lambda=0.5,
        coh_tiles=coh, coh_threshold=0.3
    )
    print(f"\n[A-coh] Ciblé faible cohérence: {mask3.sum()}/{n_tiles} tuiles")

    # Test niveaux progressifs
    levels = make_perturbation_levels()
    print(f"\n[Levels] {len(levels)} niveaux de perturbation:")
    for lv in levels:
        print(f"    {lv['level']}: {lv['label']}")

    print("\n✅ Module OK")