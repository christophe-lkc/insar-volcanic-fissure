import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import auc
import json


class MetricsCollector:
    """
    Collects and aggregates metrics across cross-validation loops.
    Supports extended spatial metrics.
    """
    
    def __init__(self):
        self.metrics_by_satellite = {}
        
    def add_blind_test_results(self, satellite, interferogram_name, results_cv,
                                results_feature, results_plot, spatial_results):
        """
        Adds blind test results to the collection.

        Parameters:
        -----------
        satellite : str
            Satellite name (e.g., 'S1')
        interferogram_name : str
            Interferogram name
        results_cv : dict
            Cross-validation results
        results_feature : dict
            Feature importance values
        results_plot : dict
            Plot results (including ROC curve)
        spatial_results : dict
            Spatial results from calculate_spatial_metrics_fissures
        """
        
        if satellite not in self.metrics_by_satellite:
            self.metrics_by_satellite[satellite] = {
                'blind_tests': [],
                'all_metrics': [],
                'all_features': [],
                'all_roc_curves': [],
                'all_spatial_metrics': []
            }
        
        # Extract metrics from each fold
        fold_metrics = results_cv['fold_metrics']

        # Store blind test information
        blind_test_data = {
            'interferogram': interferogram_name,
            'fold_metrics': fold_metrics,
            'features': {
                'names': results_feature['feature_names'],
                'importances': results_feature['importances']
            },
            'roc_curve': {
                # roc_curve may be empty when CV was skipped (single image
                # group -> no folds, so no ROC could be computed)
                'fpr': results_plot['roc_curve'].get('fpr'),
                'tpr': results_plot['roc_curve'].get('tpr'),
                'auc': results_plot['roc_curve'].get('auc')
            },
            'spatial_metrics': {
                # Basic metrics
                'iou': spatial_results['iou'],
                'dice': spatial_results['dice_coefficient'],

                # Detection per segment
                'detection_rate': spatial_results['detection_rate'],
                'detected_fissures': spatial_results['detected_fissures'],
                'total_fissures': spatial_results['total_fissures'],

                # Distances
                'mean_dist_pred_to_fissure': spatial_results['mean_distance_pred_to_fissure_m'],
                'median_dist_pred_to_fissure': spatial_results['median_distance_pred_to_fissure_m'],
                'mean_dist_fissure_to_pred': spatial_results['mean_distance_fissure_to_pred_m'],
                'median_dist_fissure_to_pred': spatial_results['median_distance_fissure_to_pred_m'],
                'hausdorff_distance': spatial_results['hausdorff_distance_m'],

                # False positives
                'false_positive_pixels': spatial_results['false_positive_pixels'],
                'false_alarm_rate_per_km2': spatial_results['false_alarm_rate_per_km2'],

                # Connected components
                'num_prediction_components': spatial_results['num_prediction_components'],
                'num_fissure_components': spatial_results['num_fissure_components'],
                'component_precision': spatial_results['component_precision'],

                # Parameters
                'buffer_distance': spatial_results['buffer_distance_m'],
                'pixel_size': spatial_results['pixel_size_m']
            }
        }
        
        self.metrics_by_satellite[satellite]['blind_tests'].append(blind_test_data)
        self.metrics_by_satellite[satellite]['all_metrics'].extend(fold_metrics)
        self.metrics_by_satellite[satellite]['all_features'].append(results_feature)
        # Only keep ROC curves that were actually computed (CV skipped for a
        # single-image group leaves an empty roc_curve dict)
        if results_plot['roc_curve'].get('fpr') is not None:
            self.metrics_by_satellite[satellite]['all_roc_curves'].append(results_plot['roc_curve'])
        self.metrics_by_satellite[satellite]['all_spatial_metrics'].append(blind_test_data['spatial_metrics'])
    
    def compute_blind_test_statistics(self, satellite, interferogram_name):
        """
        Computes statistics for a specific blind test.
        """
        if satellite not in self.metrics_by_satellite:
            raise ValueError(f"Satellite {satellite} not found")

        # Find the blind test
        blind_test = None
        for bt in self.metrics_by_satellite[satellite]['blind_tests']:
            if bt['interferogram'] == interferogram_name:
                blind_test = bt
                break
        
        if blind_test is None:
            raise ValueError(f"Interferogram {interferogram_name} not found")

        # Statistics on folds
        fold_metrics = blind_test['fold_metrics']
        n_folds = len(fold_metrics)

        # Calculate mean/std for each metric
        metric_names = set()

        for fold in fold_metrics:
            metric_names.update(fold.keys())

        metric_names = sorted(metric_names)
        
        self.metric_names = metric_names
        
        metrics_stats = {}
        for metric_name in metric_names:
            values = [fold[metric_name] for fold in fold_metrics if metric_name in fold]
            
            if len(values) == 0:
                continue
            
            metrics_stats[metric_name] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values)
            }

        # Add spatial metrics
        spatial = blind_test['spatial_metrics']
        
        return {
            'n_folds': n_folds,
            'metrics': metrics_stats,
            'spatial': spatial
        }
    
    def compute_satellite_statistics(self, satellite):
        """
        Computes global statistics for a satellite.
        Aggregates across all folds and all blind tests.
        """
        if satellite not in self.metrics_by_satellite:
            raise ValueError(f"Satellite {satellite} not found")

        all_metrics = self.metrics_by_satellite[satellite]['all_metrics']
        all_spatial = self.metrics_by_satellite[satellite]['all_spatial_metrics']

        # Statistics on classification metrics (aggregated across all folds)
        sat_stats = {}
        metric_names = self.metric_names
        
        for metric_name in metric_names:
            values = [fold[metric_name] for fold in all_metrics]
            if len(values) == 0:
                # No folds (CV skipped for all this satellite's blind tests)
                continue
            sat_stats[metric_name] = {
                'mean': np.mean(values),
                'std': np.std(values),
                'min': np.min(values),
                'max': np.max(values),
                'n_folds': len(values)
            }

        # Statistics on spatial metrics (aggregated across all blind tests)
        spatial_metric_names = [
            'iou', 'dice', 'detection_rate',
            'mean_dist_pred_to_fissure', 'median_dist_pred_to_fissure',
            'mean_dist_fissure_to_pred', 'median_dist_fissure_to_pred',
            'hausdorff_distance', 'false_alarm_rate_per_km2', 'component_precision'
        ]
        
        for metric_name in spatial_metric_names:
            values = [spatial[metric_name] for spatial in all_spatial
                     if not np.isinf(spatial[metric_name])]  # Exclude inf values
            
            if len(values) > 0:
                sat_stats[f'spatial_{metric_name}'] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'n_tests': len(values)
                }
            else:
                sat_stats[f'spatial_{metric_name}'] = {
                    'mean': np.nan,
                    'std': np.nan,
                    'min': np.nan,
                    'max': np.nan,
                    'n_tests': 0
                }
        
        return sat_stats
    
    def compute_mean_roc_curve(self, satellite):
        """
        Computes the mean ROC curve with std for a satellite.
        """
        sat_data = self.metrics_by_satellite[satellite]
        all_roc_curves = sat_data['all_roc_curves']

        # No ROC computed (e.g. CV skipped for all this satellite's blind tests)
        if len(all_roc_curves) == 0:
            return None

        # Interpolate all ROC curves onto a common basis
        mean_fpr = np.linspace(0, 1, 100)

        tprs = []
        aucs = []

        for roc in all_roc_curves:
            # Interpolate
            interp_tpr = np.interp(mean_fpr, roc['fpr'], roc['tpr'])
            interp_tpr[0] = 0.0
            tprs.append(interp_tpr)
            aucs.append(roc['auc'])

        # Calculate mean and std
        mean_tpr = np.mean(tprs, axis=0)
        std_tpr = np.std(tprs, axis=0)
        mean_tpr[-1] = 1.0
        
        mean_auc = np.mean(aucs)
        std_auc = np.std(aucs)
        
        tprs_upper = np.minimum(mean_tpr + std_tpr, 1)
        tprs_lower = np.maximum(mean_tpr - std_tpr, 0)
        
        return {
            'mean_fpr': mean_fpr,
            'mean_tpr': mean_tpr,
            'std_tpr': std_tpr,
            'tprs_upper': tprs_upper,
            'tprs_lower': tprs_lower,
            'mean_auc': mean_auc,
            'std_auc': std_auc,
            'n_curves': len(tprs)
        }

    def plot_global_roc_curve(self, satellite, output_path=None):
        """
        Plots the global ROC curve for a satellite.
        """
        if satellite not in self.metrics_by_satellite:
            raise ValueError(f"Satellite {satellite} not found")

        all_roc = self.metrics_by_satellite[satellite]['all_roc_curves']

        if len(all_roc) == 0:
            print(f"No ROC curve to plot for {satellite} (CV skipped for all its blind tests)")
            return

        plt.figure(figsize=(8, 8))

        # Plot each individual ROC curve in transparent gray
        for roc in all_roc:
            plt.plot(roc['fpr'], roc['tpr'], color='gray', alpha=0.3, linewidth=1)

        # Calculate and plot the mean ROC curve
        mean_fpr = np.linspace(0, 1, 100)
        mean_tpr = np.zeros_like(mean_fpr)

        for roc in all_roc:
            mean_tpr += np.interp(mean_fpr, roc['fpr'], roc['tpr'])

        mean_tpr /= len(all_roc)
        mean_auc = np.mean([roc['auc'] for roc in all_roc])
        std_auc = np.std([roc['auc'] for roc in all_roc])

        plt.plot(mean_fpr, mean_tpr, color='blue', linewidth=2,
                label=f'Mean ROC (AUC = {mean_auc:.3f} ± {std_auc:.3f})')

        # Reference line
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random classifier')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(f'ROC Curve - {satellite} (n={len(all_roc)} tests)', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(alpha=0.3)
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"Global ROC curve saved: {output_path}")
        
        plt.close()
    
    def plot_feature_importance(self, satellite, top_n=20, output_path=None):
        """
        Plots the average feature importance for a satellite.
        """
        if satellite not in self.metrics_by_satellite:
            raise ValueError(f"Satellite {satellite} not found")

        all_features = self.metrics_by_satellite[satellite]['all_features']

        # Aggregate importance values
        feature_names = all_features[0]['feature_names']
        n_features = len(feature_names)

        importance_matrix = np.zeros((len(all_features), n_features))

        for i, feat_result in enumerate(all_features):
            importance_matrix[i, :] = feat_result['importances']

        mean_importances = np.mean(importance_matrix, axis=0)
        std_importances = np.std(importance_matrix, axis=0)

        # Sort by decreasing importance
        indices = np.argsort(mean_importances)[::-1]

        # Get top_n features
        if top_n > 0:
            indices = indices[:top_n]

        sorted_names = [feature_names[i] for i in indices]
        sorted_means = mean_importances[indices]
        sorted_stds = std_importances[indices]

        # Plot
        plt.figure(figsize=(10, max(6, len(sorted_names) * 0.3)))
        y_pos = np.arange(len(sorted_names))
        
        plt.barh(y_pos, sorted_means, xerr=sorted_stds, 
                color='steelblue', alpha=0.8, capsize=3)
        plt.yticks(y_pos, sorted_names, fontsize=9)
        plt.xlabel('Mean Importance ± Std', fontsize=12)
        plt.title(f'Feature Importance - {satellite}', fontsize=14, fontweight='bold')
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"Feature importance plot saved: {output_path}")
        
        plt.close()
    
    def export_summary_table(self, output_path=None):
        """
        Exports a summary table of all metrics (classification + spatial).
        """
        summary_data = []

        for satellite in self.metrics_by_satellite.keys():
            sat_stats = self.compute_satellite_statistics(satellite)

            # Classification metrics (absent when CV was skipped for all of
            # this satellite's blind tests)
            for metric_name in self.metric_names:
                if metric_name not in sat_stats:
                    continue
                metric_data = sat_stats[metric_name]
                summary_data.append({
                    'Satellite': satellite,
                    'Type': 'Classification',
                    'Metric': metric_name.upper(),
                    'Mean': f"{metric_data['mean']:.4f}",
                    'Std': f"{metric_data['std']:.4f}",
                    'Min': f"{metric_data['min']:.4f}",
                    'Max': f"{metric_data['max']:.4f}",
                    'N': metric_data['n_folds']
                })

            # Spatial metrics
            spatial_metrics = [
                'spatial_iou', 'spatial_dice', 'spatial_detection_rate',
                'spatial_mean_dist_pred_to_fissure', 'spatial_hausdorff_distance',
                'spatial_false_alarm_rate_per_km2', 'spatial_component_precision'
            ]
            
            for metric_name in spatial_metrics:
                if metric_name in sat_stats:
                    metric_data = sat_stats[metric_name]
                    display_name = metric_name.replace('spatial_', '').replace('_', ' ').title()
                    
                    summary_data.append({
                        'Satellite': satellite,
                        'Type': 'Spatial',
                        'Metric': display_name,
                        'Mean': f"{metric_data['mean']:.4f}" if not np.isnan(metric_data['mean']) else 'N/A',
                        'Std': f"{metric_data['std']:.4f}" if not np.isnan(metric_data['std']) else 'N/A',
                        'Min': f"{metric_data['min']:.4f}" if not np.isnan(metric_data['min']) else 'N/A',
                        'Max': f"{metric_data['max']:.4f}" if not np.isnan(metric_data['max']) else 'N/A',
                        'N': metric_data['n_tests']
                    })
        
        df = pd.DataFrame(summary_data)
        
        if output_path:
            df.to_csv(output_path, index=False)
            print(f"Summary table saved: {output_path}")
        
        return df
    
    def export_detailed_results(self, output_path=None):
        """
        Exports all detailed results to JSON.
        """

        def convert_to_serializable(obj):
            """
            Recursively convert numpy types to Python native types for JSON serialization.
            """
            if isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(v) for v in obj]
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            else:
                return obj

        # Convert numpy arrays to lists for JSON serialization
        export_data = {}
        
        for satellite, data in self.metrics_by_satellite.items():
            export_data[satellite] = {
                'n_blind_tests': len(data['blind_tests']),
                'blind_tests': []
            }
            
            for bt in data['blind_tests']:
                bt_export = {
                    'interferogram': bt['interferogram'],
                    'n_folds': len(bt['fold_metrics']),
                    'fold_metrics': convert_to_serializable(bt['fold_metrics']),
                    'spatial_metrics': convert_to_serializable(bt['spatial_metrics'])
                }
                export_data[satellite]['blind_tests'].append(bt_export)
        
        if output_path:
            with open(output_path, 'w') as f:
                json.dump(export_data, f, indent=2)
            print(f"Detailed results saved: {output_path}")
        
        return export_data
    
    def export_feature_importance_table(self, top_n=0, output_path=None):
        """
        Exports a table of feature importance for all satellites.

        Parameters:
        -----------
        top_n : int
            Number of top features to export (0 = all)
        """
        all_data = []

        for satellite in self.metrics_by_satellite.keys():
            all_features = self.metrics_by_satellite[satellite]['all_features']

            if len(all_features) == 0:
                continue

            feature_names = all_features[0]['feature_names']
            n_features = len(feature_names)

            importance_matrix = np.zeros((len(all_features), n_features))

            for i, feat_result in enumerate(all_features):
                importance_matrix[i, :] = feat_result['importances']

            mean_importances = np.mean(importance_matrix, axis=0)
            std_importances = np.std(importance_matrix, axis=0)

            # Sort by importance
            indices = np.argsort(mean_importances)[::-1]
            
            if top_n > 0:
                indices = indices[:top_n]
            
            for rank, idx in enumerate(indices, 1):
                all_data.append({
                    'Satellite': satellite,
                    'Rank': rank,
                    'Feature': feature_names[idx],
                    'Mean_Importance': f"{mean_importances[idx]:.6f}",
                    'Std_Importance': f"{std_importances[idx]:.6f}"
                })
        
        df = pd.DataFrame(all_data)
        
        if output_path:
            df.to_csv(output_path, index=False)
            print(f"Feature importance table saved: {output_path}")
        
        return df
    
    def plot_spatial_metrics_comparison(self, output_path=None):
        """
        Creates a plot comparing spatial metrics between satellites.
        """
        satellites = list(self.metrics_by_satellite.keys())

        if len(satellites) == 0:
            print("No data to plot")
            return

        # Metrics to compare
        metrics_to_plot = [
            ('spatial_iou', 'IoU'),
            ('spatial_dice', 'Dice Coefficient'),
            ('spatial_detection_rate', 'Detection Rate'),
            ('spatial_mean_dist_pred_to_fissure', 'Mean Dist. Pred→Fissure (m)'),
            ('spatial_false_alarm_rate_per_km2', 'False Alarm Rate (pixels/km²)'),
            ('spatial_component_precision', 'Component Precision')
        ]
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for idx, (metric_key, metric_label) in enumerate(metrics_to_plot):
            ax = axes[idx]
            
            means = []
            stds = []
            labels = []
            
            for sat in satellites:
                sat_stats = self.compute_satellite_statistics(sat)
                
                if metric_key in sat_stats:
                    means.append(sat_stats[metric_key]['mean'])
                    stds.append(sat_stats[metric_key]['std'])
                    labels.append(sat)
            
            if len(means) > 0:
                x_pos = np.arange(len(labels))
                ax.bar(x_pos, means, yerr=stds, capsize=5, 
                      color='steelblue', alpha=0.7)
                ax.set_xticks(x_pos)
                ax.set_xticklabels(labels, fontsize=11)
                ax.set_ylabel(metric_label, fontsize=11)
                ax.set_title(metric_label, fontsize=12, fontweight='bold')
                ax.grid(axis='y', alpha=0.3)
            else:
                ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                       transform=ax.transAxes, fontsize=12)
                ax.set_title(metric_label, fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"Spatial metrics comparison saved: {output_path}")
        
        plt.close()
    
    
    def export_spatial_metrics_table(self, output_path=None):
        """
        Exports a detailed table of all spatial metrics.
        One row per blind test with all spatial metrics.

        Parameters:
        -----------
        output_path : str
            Path to the output CSV file

        Returns:
        --------
        pd.DataFrame : DataFrame containing all spatial metrics
        """
        all_data = []

        for satellite in self.metrics_by_satellite.keys():
            blind_tests = self.metrics_by_satellite[satellite]['blind_tests']

            for bt in blind_tests:
                spatial = bt['spatial_metrics']

                row = {
                    'Satellite': satellite,
                    'Interferogram': bt['interferogram'],

                    # Basic metrics
                    'IoU': spatial['iou'],
                    'Dice_Coefficient': spatial['dice'],

                    # Detection per segment
                    'Detection_Rate': spatial['detection_rate'],
                    'Detected_Fissures': spatial['detected_fissures'],
                    'Total_Fissures': spatial['total_fissures'],

                    # Distances (in meters)
                    'Mean_Dist_Pred_to_Fissure_m': spatial['mean_dist_pred_to_fissure'],
                    'Median_Dist_Pred_to_Fissure_m': spatial['median_dist_pred_to_fissure'],
                    'Mean_Dist_Fissure_to_Pred_m': spatial['mean_dist_fissure_to_pred'],
                    'Median_Dist_Fissure_to_Pred_m': spatial['median_dist_fissure_to_pred'],
                    'Hausdorff_Distance_m': spatial['hausdorff_distance'],

                    # False positives
                    'False_Positive_Pixels': spatial['false_positive_pixels'],
                    'False_Alarm_Rate_per_km2': spatial['false_alarm_rate_per_km2'],

                    # Connected components
                    'Num_Prediction_Components': spatial['num_prediction_components'],
                    'Num_Fissure_Components': spatial['num_fissure_components'],
                    'Component_Precision': spatial['component_precision'],

                    # Parameters
                    'Buffer_Distance_m': spatial['buffer_distance'],
                    'Pixel_Size_m': spatial['pixel_size']
                }
                
                all_data.append(row)
        
        df = pd.DataFrame(all_data)
        
        if output_path:
            df.to_csv(output_path, index=False)
            print(f"Spatial metrics table saved: {output_path}")
        
        return df


    def export_spatial_metrics_summary(self, output_path=None):
        """
        Exports a summary table of spatial metrics by satellite
        (mean ± std for each metric).

        Parameters:
        -----------
        output_path : str
            Path to the output CSV file

        Returns:
        --------
        pd.DataFrame : DataFrame with aggregated statistics by satellite
        """
        summary_data = []
        
        spatial_metrics_config = [
            ('spatial_iou', 'IoU', '.4f'),
            ('spatial_dice', 'Dice', '.4f'),
            ('spatial_detection_rate', 'Detection_Rate', '.4f'),
            ('spatial_mean_dist_pred_to_fissure', 'Mean_Dist_Pred_to_Fissure_m', '.2f'),
            ('spatial_median_dist_pred_to_fissure', 'Median_Dist_Pred_to_Fissure_m', '.2f'),
            ('spatial_mean_dist_fissure_to_pred', 'Mean_Dist_Fissure_to_Pred_m', '.2f'),
            ('spatial_median_dist_fissure_to_pred', 'Median_Dist_Fissure_to_Pred_m', '.2f'),
            ('spatial_hausdorff_distance', 'Hausdorff_Distance_m', '.2f'),
            ('spatial_false_alarm_rate_per_km2', 'False_Alarm_Rate_per_km2', '.2f'),
            ('spatial_component_precision', 'Component_Precision', '.4f')
        ]
        
        for satellite in self.metrics_by_satellite.keys():
            sat_stats = self.compute_satellite_statistics(satellite)
            
            row = {'Satellite': satellite}
            
            for metric_key, metric_name, fmt in spatial_metrics_config:
                if metric_key in sat_stats:
                    metric_data = sat_stats[metric_key]
                    
                    if not np.isnan(metric_data['mean']):
                        row[f'{metric_name}_Mean'] = float(f"{metric_data['mean']:{fmt}}")
                        row[f'{metric_name}_Std'] = float(f"{metric_data['std']:{fmt}}")
                        row[f'{metric_name}_Min'] = float(f"{metric_data['min']:{fmt}}")
                        row[f'{metric_name}_Max'] = float(f"{metric_data['max']:{fmt}}")
                        row[f'{metric_name}_N'] = metric_data['n_tests']
                    else:
                        row[f'{metric_name}_Mean'] = np.nan
                        row[f'{metric_name}_Std'] = np.nan
                        row[f'{metric_name}_Min'] = np.nan
                        row[f'{metric_name}_Max'] = np.nan
                        row[f'{metric_name}_N'] = 0
            
            summary_data.append(row)
        
        df = pd.DataFrame(summary_data)
        
        if output_path:
            df.to_csv(output_path, index=False)
            print(f"Spatial metrics summary saved: {output_path}")
        
        return df


    def export_spatial_metrics_compact(self, output_path=None):
        """
        Exports a compact table of spatial metrics (mean±std format).
        More readable for reports.

        Parameters:
        -----------
        output_path : str
            Path to the output CSV file

        Returns:
        --------
        pd.DataFrame : Compact DataFrame with mean±std format
        """
        summary_data = []

        spatial_metrics_config = [
            ('spatial_iou', 'IoU'),
            ('spatial_dice', 'Dice Coefficient'),
            ('spatial_detection_rate', 'Detection Rate'),
            ('spatial_mean_dist_pred_to_fissure', 'Mean Dist Pred→Fissure (m)'),
            ('spatial_hausdorff_distance', 'Hausdorff Distance (m)'),
            ('spatial_false_alarm_rate_per_km2', 'False Alarm Rate (px/km²)'),
            ('spatial_component_precision', 'Component Precision')
        ]

        for satellite in self.metrics_by_satellite.keys():
            sat_stats = self.compute_satellite_statistics(satellite)

            row = {'Satellite': satellite}

            for metric_key, metric_name in spatial_metrics_config:
                if metric_key in sat_stats:
                    metric_data = sat_stats[metric_key]

                    if not np.isnan(metric_data['mean']):
                        # Compact format: mean±std
                        row[metric_name] = f"{metric_data['mean']:.4f}±{metric_data['std']:.4f}"
                        row[f"{metric_name}_Range"] = f"[{metric_data['min']:.4f}, {metric_data['max']:.4f}]"
                        row[f"{metric_name}_N"] = metric_data['n_tests']
                    else:
                        row[metric_name] = "N/A"
                        row[f"{metric_name}_Range"] = "N/A"
                        row[f"{metric_name}_N"] = 0
            
            summary_data.append(row)
        
        df = pd.DataFrame(summary_data)
        
        if output_path:
            df.to_csv(output_path, index=False)
            print(f"Spatial metrics compact table saved: {output_path}")
        
        return df