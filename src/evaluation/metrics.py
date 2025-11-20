"""
Evaluation metrics for UroFusion-X
Implements AUROC, F1, ECE, C-index, iAUC, IBS, and Decision Curve Analysis
"""

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, precision_recall_curve,
    roc_curve, confusion_matrix, classification_report
)
from sklearn.calibration import calibration_curve
from lifelines.utils import concordance_index
from lifelines import KaplanMeierFitter
from scipy import integrate
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any
import warnings
warnings.filterwarnings("ignore")


class ClassificationMetrics:
    """Metrics for classification tasks (diagnosis, grading, subtyping)"""
    
    def __init__(self, num_classes, class_names=None):
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        self.reset()
    
    def reset(self):
        """Reset all accumulated metrics"""
        self.predictions = []
        self.probabilities = []
        self.targets = []
    
    def update(self, predictions, targets, probabilities=None):
        """Update metrics with new batch"""
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.cpu().numpy()
        if probabilities is not None and isinstance(probabilities, torch.Tensor):
            probabilities = probabilities.cpu().numpy()
        
        self.predictions.extend(predictions.flatten())
        self.targets.extend(targets.flatten())
        
        if probabilities is not None:
            self.probabilities.extend(probabilities)
    
    def compute(self):
        """Compute all classification metrics"""
        predictions = np.array(self.predictions)
        targets = np.array(self.targets)
        probabilities = np.array(self.probabilities) if self.probabilities else None
        
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = np.mean(predictions == targets)
        
        # F1 scores
        if self.num_classes == 2:
            metrics['f1'] = f1_score(targets, predictions, average='binary')
            metrics['f1_macro'] = f1_score(targets, predictions, average='macro')
            metrics['f1_micro'] = f1_score(targets, predictions, average='micro')
        else:
            metrics['f1_macro'] = f1_score(targets, predictions, average='macro')
            metrics['f1_micro'] = f1_score(targets, predictions, average='micro')
            metrics['f1_weighted'] = f1_score(targets, predictions, average='weighted')
        
        # AUROC and AUPRC (if probabilities available)
        if probabilities is not None:
            if self.num_classes == 2:
                # Binary classification
                pos_probs = probabilities[:, 1] if probabilities.ndim > 1 else probabilities
                metrics['auroc'] = roc_auc_score(targets, pos_probs)
                metrics['auprc'] = average_precision_score(targets, pos_probs)
            else:
                # Multi-class classification
                try:
                    metrics['auroc_macro'] = roc_auc_score(targets, probabilities, 
                                                         multi_class='ovr', average='macro')
                    metrics['auroc_weighted'] = roc_auc_score(targets, probabilities, 
                                                            multi_class='ovr', average='weighted')
                except:
                    metrics['auroc_macro'] = 0.0
                    metrics['auroc_weighted'] = 0.0
        
        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(targets, predictions)
        
        # Per-class metrics
        if probabilities is not None and len(np.unique(targets)) == self.num_classes:
            class_metrics = {}
            for i in range(self.num_classes):
                if self.num_classes == 2:
                    # Binary case
                    if i == 1:  # Positive class
                        pos_probs = probabilities[:, 1] if probabilities.ndim > 1 else probabilities
                        class_metrics[f'class_{i}_auroc'] = roc_auc_score(targets == i, pos_probs)
                else:
                    # Multi-class case
                    if np.sum(targets == i) > 0:  # Check if class exists in targets
                        try:
                            class_metrics[f'class_{i}_auroc'] = roc_auc_score(
                                targets == i, probabilities[:, i])
                        except:
                            class_metrics[f'class_{i}_auroc'] = 0.0
            
            metrics.update(class_metrics)
        
        return metrics
    
    def compute_ece(self, probabilities, targets, n_bins=15):
        """Compute Expected Calibration Error"""
        if isinstance(probabilities, torch.Tensor):
            probabilities = probabilities.cpu().numpy()
        if isinstance(targets, torch.Tensor):
            targets = targets.cpu().numpy()
        
        if self.num_classes == 2:
            # Binary classification
            pos_probs = probabilities[:, 1] if probabilities.ndim > 1 else probabilities
            bin_boundaries = np.linspace(0, 1, n_bins + 1)
            bin_lowers = bin_boundaries[:-1]
            bin_uppers = bin_boundaries[1:]
            
            ece = 0.0
            for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
                in_bin = (pos_probs > bin_lower) & (pos_probs <= bin_upper)
                prop_in_bin = in_bin.mean()
                
                if prop_in_bin > 0:
                    accuracy_in_bin = targets[in_bin].mean()
                    avg_confidence_in_bin = pos_probs[in_bin].mean()
                    ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        else:
            # Multi-class classification
            confidences = np.max(probabilities, axis=1)
            predictions = np.argmax(probabilities, axis=1)
            accuracies = (predictions == targets)
            
            bin_boundaries = np.linspace(0, 1, n_bins + 1)
            bin_lowers = bin_boundaries[:-1]
            bin_uppers = bin_boundaries[1:]
            
            ece = 0.0
            for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
                in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
                prop_in_bin = in_bin.mean()
                
                if prop_in_bin > 0:
                    accuracy_in_bin = accuracies[in_bin].mean()
                    avg_confidence_in_bin = confidences[in_bin].mean()
                    ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        return ece


class SurvivalMetrics:
    """Metrics for survival analysis"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all accumulated metrics"""
        self.risk_scores = []
        self.durations = []
        self.events = []
        self.predicted_hazards = []
    
    def update(self, risk_scores, durations, events, predicted_hazards=None):
        """Update metrics with new batch"""
        if isinstance(risk_scores, torch.Tensor):
            risk_scores = risk_scores.cpu().numpy()
        if isinstance(durations, torch.Tensor):
            durations = durations.cpu().numpy()
        if isinstance(events, torch.Tensor):
            events = events.cpu().numpy()
        
        self.risk_scores.extend(risk_scores.flatten())
        self.durations.extend(durations.flatten())
        self.events.extend(events.flatten())
        
        if predicted_hazards is not None:
            if isinstance(predicted_hazards, torch.Tensor):
                predicted_hazards = predicted_hazards.cpu().numpy()
            self.predicted_hazards.extend(predicted_hazards)
    
    def compute_c_index(self):
        """Compute Concordance Index (C-index)"""
        if len(self.risk_scores) == 0:
            return 0.0
        
        try:
            # Higher risk scores should correspond to shorter survival (higher hazard)
            # So we use negative risk scores for concordance index
            c_index = concordance_index(
                self.durations, 
                [-score for score in self.risk_scores],  # Negative for proper ordering
                self.events
            )
            return c_index
        except:
            return 0.5  # Random performance
    
    def compute_iauc(self, times=None):
        """Compute Integrated Area Under the ROC Curve (iAUC)"""
        if times is None:
            # Use quartiles of observed times
            times = np.percentile(self.durations, [25, 50, 75])
        
        aucs = []
        for t in times:
            try:
                # Create binary outcome: event before time t
                binary_outcome = ((np.array(self.durations) <= t) & 
                                (np.array(self.events) == 1)).astype(int)
                
                if len(np.unique(binary_outcome)) > 1:  # Need both classes
                    auc = roc_auc_score(binary_outcome, self.risk_scores)
                    aucs.append(auc)
            except:
                continue
        
        return np.mean(aucs) if aucs else 0.5
    
    def compute_ibs(self, times=None):
        """Compute Integrated Brier Score (IBS)"""
        if not self.predicted_hazards or times is None:
            return float('inf')
        
        # This is a simplified implementation
        # In practice, would need more sophisticated survival probability estimation
        brier_scores = []
        
        for t_idx, t in enumerate(times):
            # Estimate survival probabilities at time t
            # This would typically use Kaplan-Meier or other methods
            
            # Simplified: use exponential survival model
            survival_probs = []
            for i, hazards in enumerate(self.predicted_hazards):
                # Cumulative hazard up to time t
                if isinstance(hazards, np.ndarray) and len(hazards.shape) > 1:
                    # DeepHit format: [num_risks, num_durations]
                    cum_hazard = np.sum(hazards[:, :min(t_idx+1, hazards.shape[1])])
                else:
                    # Simple risk score
                    cum_hazard = hazards * t
                
                surv_prob = np.exp(-cum_hazard)
                survival_probs.append(surv_prob)
            
            # Compute Brier score for this time point
            actual_survival = (np.array(self.durations) > t).astype(float)
            brier_score = np.mean((np.array(survival_probs) - actual_survival) ** 2)
            brier_scores.append(brier_score)
        
        return np.mean(brier_scores)
    
    def compute(self, times=None):
        """Compute all survival metrics"""
        metrics = {}
        
        metrics['c_index'] = self.compute_c_index()
        metrics['iauc'] = self.compute_iauc(times)
        
        if self.predicted_hazards and times is not None:
            metrics['ibs'] = self.compute_ibs(times)
        
        return metrics


class DecisionCurveAnalysis:
    """Decision Curve Analysis for clinical utility assessment"""
    
    def __init__(self, threshold_range=(0.01, 0.99), n_thresholds=100):
        self.threshold_range = threshold_range
        self.n_thresholds = n_thresholds
        self.thresholds = np.linspace(threshold_range[0], threshold_range[1], n_thresholds)
    
    def compute_net_benefit(self, probabilities, outcomes, threshold):
        """Compute net benefit for a given threshold"""
        if isinstance(probabilities, torch.Tensor):
            probabilities = probabilities.cpu().numpy()
        if isinstance(outcomes, torch.Tensor):
            outcomes = outcomes.cpu().numpy()
        
        # Binary decisions based on threshold
        decisions = (probabilities >= threshold).astype(int)
        
        # True positives and false positives
        tp = np.sum((decisions == 1) & (outcomes == 1))
        fp = np.sum((decisions == 1) & (outcomes == 0))
        n = len(outcomes)
        
        # Net benefit calculation
        net_benefit = (tp / n) - (fp / n) * (threshold / (1 - threshold))
        
        return net_benefit
    
    def analyze(self, probabilities, outcomes):
        """Perform decision curve analysis"""
        net_benefits = []
        
        for threshold in self.thresholds:
            nb = self.compute_net_benefit(probabilities, outcomes, threshold)
            net_benefits.append(nb)
        
        # Net benefit for treat-all strategy
        prevalence = np.mean(outcomes)
        treat_all_nb = [prevalence - (1 - prevalence) * (t / (1 - t)) 
                       for t in self.thresholds]
        
        # Net benefit for treat-none strategy (always 0)
        treat_none_nb = [0.0] * len(self.thresholds)
        
        return {
            'thresholds': self.thresholds,
            'net_benefit': np.array(net_benefits),
            'treat_all': np.array(treat_all_nb),
            'treat_none': np.array(treat_none_nb)
        }
    
    def plot(self, results, title="Decision Curve Analysis"):
        """Plot decision curve analysis results"""
        plt.figure(figsize=(10, 6))
        
        plt.plot(results['thresholds'], results['net_benefit'], 
                label='Model', linewidth=2, color='blue')
        plt.plot(results['thresholds'], results['treat_all'], 
                label='Treat All', linewidth=2, color='red', linestyle='--')
        plt.plot(results['thresholds'], results['treat_none'], 
                label='Treat None', linewidth=2, color='gray', linestyle=':')
        
        plt.xlabel('Threshold Probability')
        plt.ylabel('Net Benefit')
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xlim(0, 1)
        
        return plt.gcf()


class BootstrapEvaluator:
    """Bootstrap evaluation for confidence intervals"""
    
    def __init__(self, n_bootstrap=1000, confidence_level=0.95, random_seed=42):
        self.n_bootstrap = n_bootstrap
        self.confidence_level = confidence_level
        self.random_seed = random_seed
        np.random.seed(random_seed)
    
    def bootstrap_metric(self, metric_func, *args, **kwargs):
        """Compute bootstrap confidence intervals for a metric"""
        n_samples = len(args[0])  # Assume first argument contains the data
        bootstrap_scores = []
        
        for _ in range(self.n_bootstrap):
            # Bootstrap sampling
            indices = np.random.choice(n_samples, size=n_samples, replace=True)
            
            # Apply indices to all arguments
            bootstrap_args = []
            for arg in args:
                if isinstance(arg, (list, np.ndarray)):
                    bootstrap_args.append(np.array(arg)[indices])
                else:
                    bootstrap_args.append(arg)
            
            # Compute metric for bootstrap sample
            try:
                score = metric_func(*bootstrap_args, **kwargs)
                bootstrap_scores.append(score)
            except:
                continue
        
        if not bootstrap_scores:
            return {'mean': 0.0, 'std': 0.0, 'ci_lower': 0.0, 'ci_upper': 0.0}
        
        # Compute statistics
        bootstrap_scores = np.array(bootstrap_scores)
        alpha = 1 - self.confidence_level
        
        return {
            'mean': np.mean(bootstrap_scores),
            'std': np.std(bootstrap_scores),
            'ci_lower': np.percentile(bootstrap_scores, 100 * alpha / 2),
            'ci_upper': np.percentile(bootstrap_scores, 100 * (1 - alpha / 2))
        }


class ComprehensiveEvaluator:
    """Comprehensive evaluation combining all metrics"""
    
    def __init__(self, task_configs):
        """
        Args:
            task_configs: Dict with task configurations
                e.g., {'diagnosis': {'num_classes': 3, 'class_names': ['Normal', 'Benign', 'Malignant']}}
        """
        self.task_configs = task_configs
        self.classification_metrics = {}
        self.survival_metrics = SurvivalMetrics()
        self.dca = DecisionCurveAnalysis()
        self.bootstrap_evaluator = BootstrapEvaluator()
        
        # Initialize classification metrics for each task
        for task, config in task_configs.items():
            if 'num_classes' in config:
                self.classification_metrics[task] = ClassificationMetrics(
                    config['num_classes'], 
                    config.get('class_names')
                )
    
    def update(self, predictions, targets, task_name=None):
        """Update metrics with new predictions"""
        if task_name == 'survival':
            # Survival task
            self.survival_metrics.update(
                predictions.get('risk_scores', predictions.get('survival')),
                targets.get('durations', targets.get('duration')),
                targets.get('events', targets.get('event')),
                predictions.get('hazards')
            )
        elif task_name in self.classification_metrics:
            # Classification task
            preds = predictions.get(task_name)
            targs = targets.get(task_name)
            probs = predictions.get(f'{task_name}_probs')
            
            if preds is not None and targs is not None:
                self.classification_metrics[task_name].update(preds, targs, probs)
    
    def compute_all(self, include_bootstrap=True):
        """Compute all metrics"""
        results = {}
        
        # Classification metrics
        for task_name, metrics in self.classification_metrics.items():
            task_results = metrics.compute()
            
            # Add ECE if probabilities available
            if metrics.probabilities:
                ece = metrics.compute_ece(
                    np.array(metrics.probabilities), 
                    np.array(metrics.targets)
                )
                task_results['ece'] = ece
            
            results[task_name] = task_results
        
        # Survival metrics
        if self.survival_metrics.durations:
            survival_results = self.survival_metrics.compute()
            results['survival'] = survival_results
        
        # Bootstrap confidence intervals (if requested)
        if include_bootstrap:
            bootstrap_results = {}
            
            for task_name, metrics in self.classification_metrics.items():
                if metrics.probabilities and task_name in self.task_configs:
                    # Bootstrap AUROC
                    if self.task_configs[task_name]['num_classes'] == 2:
                        probs = np.array(metrics.probabilities)
                        pos_probs = probs[:, 1] if probs.ndim > 1 else probs
                        
                        auroc_bootstrap = self.bootstrap_evaluator.bootstrap_metric(
                            roc_auc_score, metrics.targets, pos_probs
                        )
                        bootstrap_results[f'{task_name}_auroc'] = auroc_bootstrap
            
            # Bootstrap C-index for survival
            if self.survival_metrics.durations:
                c_index_bootstrap = self.bootstrap_evaluator.bootstrap_metric(
                    concordance_index,
                    self.survival_metrics.durations,
                    [-score for score in self.survival_metrics.risk_scores],
                    self.survival_metrics.events
                )
                bootstrap_results['survival_c_index'] = c_index_bootstrap
            
            results['bootstrap'] = bootstrap_results
        
        return results
    
    def reset_all(self):
        """Reset all metrics"""
        for metrics in self.classification_metrics.values():
            metrics.reset()
        self.survival_metrics.reset()


# Example usage and testing
if __name__ == "__main__":
    print("Testing evaluation metrics...")
    
    # Test classification metrics
    print("\nTesting Classification Metrics...")
    cls_metrics = ClassificationMetrics(num_classes=3, 
                                      class_names=['Normal', 'Benign', 'Malignant'])
    
    # Generate dummy data
    np.random.seed(42)
    n_samples = 1000
    
    # Dummy predictions and targets
    targets = np.random.choice(3, n_samples)
    probabilities = np.random.dirichlet([1, 1, 1], n_samples)
    predictions = np.argmax(probabilities, axis=1)
    
    cls_metrics.update(predictions, targets, probabilities)
    cls_results = cls_metrics.compute()
    
    print("Classification Results:")
    for key, value in cls_results.items():
        if key != 'confusion_matrix':
            print(f"  {key}: {value:.4f}")
    
    # Test ECE
    ece = cls_metrics.compute_ece(probabilities, targets)
    print(f"  ECE: {ece:.4f}")
    
    # Test survival metrics
    print("\nTesting Survival Metrics...")
    surv_metrics = SurvivalMetrics()
    
    # Generate dummy survival data
    risk_scores = np.random.randn(n_samples)
    durations = np.random.exponential(50, n_samples)
    events = np.random.choice([0, 1], n_samples, p=[0.3, 0.7])
    
    surv_metrics.update(risk_scores, durations, events)
    surv_results = surv_metrics.compute()
    
    print("Survival Results:")
    for key, value in surv_results.items():
        print(f"  {key}: {value:.4f}")
    
    # Test Decision Curve Analysis
    print("\nTesting Decision Curve Analysis...")
    dca = DecisionCurveAnalysis()
    
    # Binary classification for DCA
    binary_targets = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
    binary_probs = np.random.beta(2, 5, n_samples)  # Skewed probabilities
    
    dca_results = dca.analyze(binary_probs, binary_targets)
    print(f"DCA computed for {len(dca_results['thresholds'])} thresholds")
    print(f"Max net benefit: {np.max(dca_results['net_benefit']):.4f}")
    
    # Test comprehensive evaluator
    print("\nTesting Comprehensive Evaluator...")
    task_configs = {
        'diagnosis': {'num_classes': 3, 'class_names': ['Normal', 'Benign', 'Malignant']},
        'grading': {'num_classes': 4, 'class_names': ['G1', 'G2', 'G3', 'G4']}
    }
    
    evaluator = ComprehensiveEvaluator(task_configs)
    
    # Update with dummy data
    predictions = {
        'diagnosis': predictions,
        'diagnosis_probs': probabilities,
        'grading': np.random.choice(4, n_samples),
        'grading_probs': np.random.dirichlet([1, 1, 1, 1], n_samples),
        'risk_scores': risk_scores
    }
    
    targets = {
        'diagnosis': targets,
        'grading': np.random.choice(4, n_samples),
        'durations': durations,
        'events': events
    }
    
    evaluator.update(predictions, targets, 'diagnosis')
    evaluator.update(predictions, targets, 'grading')
    evaluator.update(predictions, targets, 'survival')
    
    comprehensive_results = evaluator.compute_all(include_bootstrap=False)  # Skip bootstrap for speed
    
    print("Comprehensive Results:")
    for task, results in comprehensive_results.items():
        print(f"\n{task.upper()}:")
        if isinstance(results, dict):
            for metric, value in results.items():
                if metric != 'confusion_matrix':
                    print(f"  {metric}: {value:.4f}")
    
    print("\nAll evaluation metrics tested successfully!")
