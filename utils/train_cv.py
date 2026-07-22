import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

from utils.preprocess import extract_features

def select_input_features(ds_cv, verbose=0):
    """
    Sélectionne et extrait les features d'entrée pour le modèle.
    
    Si la taille des imagettes context et central est équivalente,
    utilise uniquement les features context. Sinon, stack l'ensemble.
    
    Parameters:
    -----------
    ds_cv : dict
        Dictionnaire contenant les données préparées pour CV
    verbose : int
        Niveau de verbosité (0, 1, 2)
    
    Returns:
    --------
    tuple : (X_features, feature_names)
        - X_features : array de features (n_samples, n_features)
        - feature_names : liste des noms de features
    """
    
    # Récupérer les shapes pour vérifier les tailles
    central_shape = ds_cv['X_wrapped_central'].shape[1:]  # (height, width)
    context_shape = ds_cv['X_wrapped_context'].shape[1:]  # (height, width)
    
    if verbose >= 1:
        print(f"\n{'='*60}")
        print("SÉLECTION DES FEATURES D'ENTRÉE")
        print(f"{'='*60}")
        print(f"Shape central: {central_shape}")
        print(f"Shape context: {context_shape}")
    
    # Vérifier si les tailles sont équivalentes
    shapes_equivalent = (central_shape == context_shape)
    
    # Cohérence disponible ?
    has_coh = ds_cv.get('X_coh_context') is not None

    if shapes_equivalent:
        # ====================================================================
        # CAS 1: Tailles équivalentes → Utiliser uniquement CONTEXT
        # ====================================================================
        if verbose >= 1:
            print(f"\n✓ Tailles équivalentes → Utilisation uniquement des features CONTEXT"
                  + (" (+ cohérence)" if has_coh else ""))
        
        # Extraire features context uniquement
        X_wrapped_context_features, wrapped_context_feature_names = extract_features(
            ds_cv['X_wrapped_context'], prefix='wrap_context', is_wrapped=True, verbose=0
        )
        X_unwrapped_context_features, unwrapped_context_feature_names = extract_features(
            ds_cv['X_unwrapped_context'], prefix='unwrap_context', is_wrapped=False, verbose=0
        )
        
        # Concatenation
        feature_names = (
            wrapped_context_feature_names +
            unwrapped_context_feature_names
        )
        feature_blocks = [
            X_wrapped_context_features,
            X_unwrapped_context_features
        ]

        # Features cohérence (mêmes features spatiales, is_wrapped='coh' pour bruit only)
        if has_coh:
            X_coh_context_features, coh_context_feature_names = extract_features(
                ds_cv['X_coh_context'], prefix='coh_context', is_wrapped='coh', verbose=0
            )
            feature_names = feature_names + coh_context_feature_names
            feature_blocks.append(X_coh_context_features)

        X_features = np.hstack(feature_blocks)
        
        if verbose >= 1:
            print(f"  - Wrapped context: {X_wrapped_context_features.shape}")
            print(f"  - Unwrapped context: {X_unwrapped_context_features.shape}")
            if has_coh:
                print(f"  - Coherence context: {X_coh_context_features.shape}")
            print(f"  → Total features: {X_features.shape}")
    
    else:
        # ====================================================================
        # CAS 2: Tailles différentes → Stack CENTRAL + CONTEXT
        # ====================================================================
        if verbose >= 1:
            print(f"\n✓ Tailles différentes → Stack CENTRAL + CONTEXT"
                  + (" (+ cohérence)" if has_coh else ""))
        
        # Extraire features central
        X_wrapped_central_features, wrapped_central_feature_names = extract_features(
            ds_cv['X_wrapped_central'], prefix='wrap_central', is_wrapped=True, verbose=0
        )
        X_unwrapped_central_features, unwrapped_central_feature_names = extract_features(
            ds_cv['X_unwrapped_central'], prefix='unwrap_central', is_wrapped=False, verbose=0
        )
        
        # Extraire features context
        X_wrapped_context_features, wrapped_context_feature_names = extract_features(
            ds_cv['X_wrapped_context'], prefix='wrap_context', is_wrapped=True, verbose=0
        )
        X_unwrapped_context_features, unwrapped_context_feature_names = extract_features(
            ds_cv['X_unwrapped_context'], prefix='unwrap_context', is_wrapped=False, verbose=0
        )
        
        # Concatenation complète
        feature_names = (
            wrapped_central_feature_names +
            unwrapped_central_feature_names +
            wrapped_context_feature_names +
            unwrapped_context_feature_names
        )
        feature_blocks = [
            X_wrapped_central_features,
            X_unwrapped_central_features,
            X_wrapped_context_features,
            X_unwrapped_context_features
        ]

        # Features cohérence central + context (2 features simples par région)
        if has_coh:
            X_coh_central_features, coh_central_feature_names = extract_features(
                ds_cv['X_coh_central'], prefix='coh_central', is_wrapped='coh', verbose=0
            )
            X_coh_context_features, coh_context_feature_names = extract_features(
                ds_cv['X_coh_context'], prefix='coh_context', is_wrapped='coh', verbose=0
            )
            feature_names = (feature_names
                             + coh_central_feature_names
                             + coh_context_feature_names)
            feature_blocks.append(X_coh_central_features)
            feature_blocks.append(X_coh_context_features)

        X_features = np.hstack(feature_blocks)
        
        if verbose >= 1:
            print(f"  - Wrapped central: {X_wrapped_central_features.shape}")
            print(f"  - Unwrapped central: {X_unwrapped_central_features.shape}")
            print(f"  - Wrapped context: {X_wrapped_context_features.shape}")
            print(f"  - Unwrapped context: {X_unwrapped_context_features.shape}")
            if has_coh:
                print(f"  - Coherence central: {X_coh_central_features.shape}")
                print(f"  - Coherence context: {X_coh_context_features.shape}")
            print(f"  → Total features: {X_features.shape}")
    
    if verbose >= 1:
        print(f"\n{'='*60}")
        print(f"RÉSUMÉ FEATURES")
        print(f"{'='*60}")
        print(f"Nombre de samples: {X_features.shape[0]}")
        print(f"Nombre de features: {X_features.shape[1]}")
        print(f"Mode: {'CONTEXT ONLY' if shapes_equivalent else 'CENTRAL + CONTEXT'}")
        print(f"{'='*60}\n")
    
    return X_features, feature_names
    

def train_RF_cv(ds_cv, ds_blind=None,
                n_estimators=100, max_depth=None, 
                random_state=42, verbose=0):
    """
    Entraîne un Random Forest avec Group K-Fold Cross-Validation
    """
    groups = ds_cv['groups']
    y = ds_cv['y']
    
    X_features, feature_names = select_input_features(ds_cv, verbose=1)
    
    if ds_blind:
        X_blind, _ = select_input_features(ds_blind, verbose=1)
        if verbose>=1:
            print(f"Blind prediction of {X_blind.shape} samples")

    if verbose>=1:
        print(f"\n{'='*50}")
        print("Extraction des features spatiales...")
        print(f"\nShape finale des features: {X_features.shape}")
        print(f"Nombre de features: {len(feature_names)}")
    
    # Initialiser Group Cross Validation
    gkf = LeaveOneGroupOut()
    unique_groups = np.unique(groups)
    n_splits = len(unique_groups)

    # ---- Diagnostic des groupes AVANT la cross-validation ----
    if verbose >= 1:
        print(f"\n{'='*50}")
        print("GROUPES DE CROSS-VALIDATION (leave-one-image-out)")
        print(f"{'='*50}")
        print(f"Nombre de groupes (images uniques) : {n_splits}")
        print(f"image_idx présents : {unique_groups.tolist()}")
        # Détail tiles + fissures par groupe
        df_cv = ds_cv.get('df')
        for g in unique_groups:
            g_mask = (groups == g)
            n_tiles = int(g_mask.sum())
            n_fiss = int(y[g_mask].sum())
            if df_cv is not None and 'interferogram' in df_cv.columns:
                sub = df_cv[df_cv['image_idx'] == g]
                name = sub['interferogram'].iloc[0] if len(sub) else '?'
                date = sub['date'].iloc[0] if 'date' in sub.columns and len(sub) else '?'
                grp = sub['group'].iloc[0] if 'group' in sub.columns and len(sub) else '?'
                print(f"  image_idx={g}: {n_tiles} tiles ({n_fiss} fissures) "
                      f"| {name} | date={date} | group={grp}")
            else:
                print(f"  image_idx={g}: {n_tiles} tiles ({n_fiss} fissures)")
        print(f"{'='*50}")

    # ---- Garde-fou : LeaveOneGroupOut exige >= 2 groupes ----
    if n_splits < 2:
        print(f"\n[SKIP] Cross-validation impossible : {n_splits} seul groupe "
              f"(image_idx {unique_groups.tolist()}). "
              f"LeaveOneGroupOut requiert au moins 2 images distinctes.\n"
              f"        → Cause probable : trop peu d'images pour ce satellite "
              f"après filter_data (1 image/image_group), équilibrage "
              f"(images sans fissure retirées) et retrait de la date de blind test.")
        results = {
            'fold_metrics': [], 'models': [], 'feature_importances': [],
            'feature_names': feature_names, 'confusion_matrices': [],
            'predictions': [], 'y_true': [], 'y_proba': [], 'y_blind': [],
            # champs attendus par la suite du pipeline (plot_cv_results, etc.)
            'metrics_summary': pd.DataFrame(columns=[
                'fold', 'accuracy', 'precision', 'recall', 'f1', 'roc_auc',
                'n_train', 'n_val']),
            'cm_global': np.zeros((2, 2), dtype=int),
            'skipped': True, 'skip_reason': f'{n_splits} groupe(s) CV',
        }
        if ds_blind is not None:
            # Entraîner un modèle unique sur TOUTES les données dispo pour le blind
            rf = RandomForestClassifier(
                n_estimators=n_estimators, max_depth=max_depth,
                random_state=random_state, n_jobs=-1, class_weight='balanced',
                max_features='sqrt', min_samples_split=5, min_samples_leaf=2
            )
            rf.fit(X_features, y)
            results['models'].append(rf)
            results['feature_importances'].append(rf.feature_importances_)
            results['y_blind'].append(rf.predict(X_blind))
            print("        → Un modèle unique a tout de même été entraîné "
                  "sur toutes les tiles disponibles pour produire la prédiction blind.")
        return results

    # Stockage des résultats
    results = {
        'fold_metrics': [],
        'models': [],
        'feature_importances': [],
        'feature_names': feature_names,
        'confusion_matrices': [],
        'predictions': [],
        'y_true': [],
        'y_proba': [],
        'y_blind': []
    }
    
    if verbose>=1:    
        print(f"Entraînement Random Forest avec {n_splits} Group CV")
        print(f"Paramètres: n_estimators={n_estimators}, max_depth={max_depth}")
    
    # Cross-validation
    for fold, (train_idx, val_idx) in enumerate(gkf.split(X_features, y, groups), 1):
        if verbose>=1:
            print(f"\n{'='*20} Fold {fold}/{n_splits} {'='*20}")
        
        # Split des données
        X_train, X_val = X_features[train_idx], X_features[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        train_images = np.unique(groups[train_idx])
        val_images = np.unique(groups[val_idx])
        
        if verbose>=1:
            print(f"Train: {len(train_idx)} tiles, {y_train.sum()} fissures ({y_train.sum()/len(train_idx)*100:.1f}%)")
            print(f"Val:   {len(val_idx)} tiles, {y_val.sum()} fissures ({y_val.sum()/len(val_idx)*100:.1f}%)")
            print(f"Train images: {len(train_images)}, Val images: {len(val_images)}")
        
        # Entraîner le modèle
        rf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
            class_weight='balanced',
            max_features='sqrt',
            min_samples_split=5,
            min_samples_leaf=2
        )
        
        rf.fit(X_train, y_train)
        
        if ds_blind:
            y_blind = rf.predict(X_blind)
            results['y_blind'].append(y_blind)
        
        # Prédictions
        y_pred = rf.predict(X_val)
        y_proba = rf.predict_proba(X_val)[:, 1]
        
        # Métriques
        acc = accuracy_score(y_val, y_pred)
        prec = precision_score(y_val, y_pred, zero_division=0)
        rec = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        
        if len(np.unique(y_val)) > 1:
            auc = roc_auc_score(y_val, y_proba)
        else:
            auc = np.nan
        
        cm = confusion_matrix(y_val, y_pred)
        
        # Afficher les métriques
        if verbose>=1:
            print(f"\nMétriques:")
            print(f"  Accuracy:  {acc:.4f}")
            print(f"  Precision: {prec:.4f}")
            print(f"  Recall:    {rec:.4f}")
            print(f"  F1-Score:  {f1:.4f}")
            print(f"  ROC AUC:   {auc:.4f}" if not np.isnan(auc) else "  ROC AUC:   N/A")
            print(f"\nMatrice de confusion:")
            print(f"  TN={cm[0,0]}, FP={cm[0,1]}")
            print(f"  FN={cm[1,0]}, TP={cm[1,1]}")
        
        # Stocker les résultats
        results['fold_metrics'].append({
            'fold': fold,
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1,
            'roc_auc': auc,
            'n_train': len(train_idx),
            'n_val': len(val_idx)
        })
        results['models'].append(rf)
        results['feature_importances'].append(rf.feature_importances_)
        results['confusion_matrices'].append(cm)
        results['predictions'].extend(y_pred)
        results['y_true'].extend(y_val)
        results['y_proba'].extend(y_proba)
    
    # Résumé global
    if verbose>=1:
        print("RÉSUMÉ GLOBAL")
    
    metrics_df = pd.DataFrame(results['fold_metrics'])
    
    for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
        mean_val = metrics_df[metric].mean()
        std_val = metrics_df[metric].std()
        if verbose>=1:
            print(f"{metric.capitalize():12s}: {mean_val:.4f} ± {std_val:.4f}")
    
    # Matrice de confusion globale
    cm_global = np.sum(results['confusion_matrices'], axis=0)
    if verbose>=1:
        print(f"\nMatrice de confusion globale:")
        print(f"  TN={cm_global[0,0]}, FP={cm_global[0,1]}")
        print(f"  FN={cm_global[1,0]}, TP={cm_global[1,1]}")
    
    results['metrics_summary'] = metrics_df
    results['cm_global'] = cm_global
    
    return results