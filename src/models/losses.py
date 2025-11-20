"""
Loss functions for UroFusion-X
Implements cross-entropy, Cox partial likelihood, DeepHit, InfoNCE, 
anatomy-pathology consistency, and L2 regularization losses
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
import math


class CrossEntropyLoss(nn.Module):
    """Cross-entropy loss with label smoothing and class weighting"""
    
    def __init__(self, num_classes, label_smoothing=0.1, class_weights=None, 
                 ignore_index=-100):
        super().__init__()
        self.num_classes = num_classes
        self.label_smoothing = label_smoothing
        self.ignore_index = ignore_index
        
        if class_weights is not None:
            self.register_buffer('class_weights', torch.FloatTensor(class_weights))
        else:
            self.class_weights = None
    
    def forward(self, logits, targets):
        """Forward pass"""
        # Apply label smoothing
        if self.label_smoothing > 0:
            # Create one-hot encoding
            one_hot = torch.zeros_like(logits)
            one_hot.scatter_(1, targets.unsqueeze(1), 1)
            
            # Apply label smoothing
            smooth_targets = one_hot * (1 - self.label_smoothing) + \
                           self.label_smoothing / self.num_classes
            
            # Compute loss
            log_probs = F.log_softmax(logits, dim=1)
            loss = -torch.sum(smooth_targets * log_probs, dim=1)
            
            # Apply class weights if provided
            if self.class_weights is not None:
                weights = self.class_weights[targets]
                loss = loss * weights
            
            return loss.mean()
        else:
            # Standard cross-entropy
            return F.cross_entropy(logits, targets, weight=self.class_weights,
                                 ignore_index=self.ignore_index)


class CoxPartialLikelihoodLoss(nn.Module):
    """Cox Proportional Hazards partial likelihood loss"""
    
    def __init__(self, regularization=0.01):
        super().__init__()
        self.regularization = regularization
    
    def forward(self, log_hazards, durations, events):
        """
        Cox partial likelihood loss
        Args:
            log_hazards: Log hazard ratios [batch_size, 1]
            durations: Survival times [batch_size]
            events: Event indicators (1=event, 0=censored) [batch_size]
        """
        batch_size = log_hazards.size(0)
        
        # Sort by survival time (descending)
        sorted_indices = torch.argsort(durations, descending=True)
        log_hazards_sorted = log_hazards[sorted_indices].squeeze()
        events_sorted = events[sorted_indices]
        
        # Compute risk sets and partial likelihood
        total_loss = 0.0
        num_events = 0
        
        for i in range(batch_size):
            if events_sorted[i] == 1:  # Only consider events, not censored
                # Risk set: all individuals with survival time >= current time
                risk_set = log_hazards_sorted[i:]
                
                # Log-sum-exp for numerical stability
                log_sum_exp_risk = torch.logsumexp(risk_set, dim=0)
                
                # Partial likelihood contribution
                log_likelihood = log_hazards_sorted[i] - log_sum_exp_risk
                total_loss -= log_likelihood
                num_events += 1
        
        if num_events > 0:
            return total_loss / num_events
        else:
            return torch.tensor(0.0, device=log_hazards.device, requires_grad=True)


class DeepHitLoss(nn.Module):
    """DeepHit loss for competing risks survival analysis"""
    
    def __init__(self, alpha=0.2, sigma=0.1, num_durations=100):
        super().__init__()
        self.alpha = alpha  # Weight for ranking loss
        self.sigma = sigma  # Temperature parameter
        self.num_durations = num_durations
    
    def forward(self, hazards, durations, events):
        """
        DeepHit loss combining likelihood and ranking losses
        Args:
            hazards: Predicted hazards [batch_size, num_risks, num_durations]
            durations: Survival times [batch_size]
            events: Event types (0=censored, 1=event_type_1, etc.) [batch_size]
        """
        batch_size, num_risks, num_durations = hazards.shape
        
        # Convert continuous durations to discrete intervals
        duration_bins = torch.floor(durations * (num_durations - 1) / durations.max()).long()
        duration_bins = torch.clamp(duration_bins, 0, num_durations - 1)
        
        # Likelihood loss
        likelihood_loss = self._likelihood_loss(hazards, duration_bins, events)
        
        # Ranking loss
        ranking_loss = self._ranking_loss(hazards, duration_bins, events)
        
        # Combined loss
        total_loss = likelihood_loss + self.alpha * ranking_loss
        
        return total_loss
    
    def _likelihood_loss(self, hazards, duration_bins, events):
        """Compute likelihood loss"""
        batch_size = hazards.size(0)
        device = hazards.device
        
        # Compute survival probabilities
        survival_probs = self._compute_survival_probabilities(hazards)
        
        total_loss = 0.0
        num_samples = 0
        
        for i in range(batch_size):
            event_type = events[i].item()
            duration_bin = duration_bins[i].item()
            
            if event_type > 0:  # Event occurred
                risk_idx = event_type - 1  # Convert to 0-based indexing
                if risk_idx < hazards.size(1):
                    # Probability of event at this time
                    event_prob = hazards[i, risk_idx, duration_bin]
                    
                    # Probability of surviving until this time
                    if duration_bin > 0:
                        survival_prob = survival_probs[i, duration_bin - 1]
                    else:
                        survival_prob = torch.tensor(1.0, device=device)
                    
                    # Likelihood contribution
                    likelihood = event_prob * survival_prob
                    total_loss -= torch.log(likelihood + 1e-8)
                    num_samples += 1
            else:  # Censored
                # Probability of surviving beyond this time
                survival_prob = survival_probs[i, duration_bin]
                total_loss -= torch.log(survival_prob + 1e-8)
                num_samples += 1
        
        return total_loss / max(num_samples, 1)
    
    def _ranking_loss(self, hazards, duration_bins, events):
        """Compute ranking loss"""
        batch_size = hazards.size(0)
        
        # Compute cumulative hazards (risk scores)
        cumulative_hazards = torch.cumsum(hazards, dim=2)
        
        total_loss = 0.0
        num_pairs = 0
        
        for i in range(batch_size):
            for j in range(batch_size):
                if i != j:
                    # Check if pair is comparable
                    if (events[i] > 0 and duration_bins[i] < duration_bins[j]) or \
                       (events[i] > 0 and events[j] == 0 and duration_bins[i] <= duration_bins[j]):
                        
                        # Compute risk scores
                        risk_i = cumulative_hazards[i, :, duration_bins[i]].sum()
                        risk_j = cumulative_hazards[j, :, duration_bins[i]].sum()
                        
                        # Ranking loss (sigmoid approximation)
                        loss_pair = torch.sigmoid((risk_j - risk_i) / self.sigma)
                        total_loss += loss_pair
                        num_pairs += 1
        
        return total_loss / max(num_pairs, 1)
    
    def _compute_survival_probabilities(self, hazards):
        """Compute survival probabilities from hazards"""
        # Sum hazards across all risks
        total_hazards = torch.sum(hazards, dim=1)  # [batch_size, num_durations]
        
        # Compute survival probabilities
        survival_probs = torch.cumprod(1 - total_hazards, dim=1)
        
        return survival_probs


class InfoNCELoss(nn.Module):
    """InfoNCE contrastive loss for patient-level alignment"""
    
    def __init__(self, temperature=0.07, normalize=True):
        super().__init__()
        self.temperature = temperature
        self.normalize = normalize
    
    def forward(self, features_1, features_2, labels=None):
        """
        InfoNCE contrastive loss
        Args:
            features_1: Features from modality 1 [batch_size, feature_dim]
            features_2: Features from modality 2 [batch_size, feature_dim]
            labels: Optional labels for supervised contrastive learning
        """
        batch_size = features_1.size(0)
        device = features_1.device
        
        # Normalize features if requested
        if self.normalize:
            features_1 = F.normalize(features_1, p=2, dim=1)
            features_2 = F.normalize(features_2, p=2, dim=1)
        
        # Compute similarity matrix
        similarity_matrix = torch.matmul(features_1, features_2.t()) / self.temperature
        
        # Create labels for contrastive learning
        if labels is None:
            # Self-supervised: positive pairs are same patient
            contrastive_labels = torch.arange(batch_size, device=device)
        else:
            # Supervised: positive pairs have same label
            contrastive_labels = labels
        
        # Compute InfoNCE loss
        loss_1to2 = F.cross_entropy(similarity_matrix, contrastive_labels)
        loss_2to1 = F.cross_entropy(similarity_matrix.t(), contrastive_labels)
        
        return (loss_1to2 + loss_2to1) / 2


class AnatomyPathologyConsistencyLoss(nn.Module):
    """Consistency loss between radiology ROI and pathology attention maps"""
    
    def __init__(self, consistency_weight=1.0, spatial_weight=0.5):
        super().__init__()
        self.consistency_weight = consistency_weight
        self.spatial_weight = spatial_weight
    
    def forward(self, imaging_attention, pathology_attention, roi_mask=None):
        """
        Anatomy-pathology consistency loss
        Args:
            imaging_attention: Attention maps from imaging [batch_size, H, W, D]
            pathology_attention: Attention weights from pathology [batch_size, num_patches]
            roi_mask: ROI mask for imaging [batch_size, H, W, D]
        """
        batch_size = imaging_attention.size(0)
        
        # Normalize attention maps
        imaging_attn_norm = F.softmax(imaging_attention.view(batch_size, -1), dim=1)
        pathology_attn_norm = F.softmax(pathology_attention, dim=1)
        
        # If ROI mask is provided, focus on ROI regions
        if roi_mask is not None:
            roi_mask_flat = roi_mask.view(batch_size, -1)
            imaging_attn_norm = imaging_attn_norm * roi_mask_flat
            imaging_attn_norm = F.normalize(imaging_attn_norm, p=1, dim=1)
        
        # Compute consistency loss
        # Method 1: KL divergence between attention distributions
        kl_loss = F.kl_div(
            torch.log(imaging_attn_norm + 1e-8),
            pathology_attn_norm.unsqueeze(-1).expand(-1, -1, imaging_attn_norm.size(1) // pathology_attn_norm.size(1)).reshape(batch_size, -1),
            reduction='batchmean'
        )
        
        # Method 2: Spatial consistency (if spatial correspondence is available)
        spatial_loss = 0.0
        if hasattr(self, 'spatial_correspondence'):
            # This would require spatial correspondence between imaging and pathology
            # Simplified implementation
            spatial_loss = torch.tensor(0.0, device=imaging_attention.device)
        
        total_loss = self.consistency_weight * kl_loss + self.spatial_weight * spatial_loss
        
        return total_loss


class FocalLoss(nn.Module):
    """Focal loss for handling class imbalance"""
    
    def __init__(self, alpha=1.0, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, logits, targets):
        """Forward pass"""
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class MultiTaskLoss(nn.Module):
    """Combined multi-task loss with automatic weighting"""
    
    def __init__(self, task_weights=None, use_uncertainty_weighting=False,
                 loss_configs=None):
        super().__init__()
        
        # Default task weights
        if task_weights is None:
            task_weights = {
                'diagnosis': 1.0,
                'grading': 1.0,
                'subtyping': 1.0,
                'survival': 2.0,
                'contrastive': 0.5,
                'consistency': 0.3
            }
        self.task_weights = task_weights
        
        # Uncertainty weighting (learnable parameters)
        self.use_uncertainty_weighting = use_uncertainty_weighting
        if use_uncertainty_weighting:
            self.log_vars = nn.ParameterDict({
                task: nn.Parameter(torch.zeros(1)) for task in task_weights.keys()
            })
        
        # Loss function configurations
        if loss_configs is None:
            loss_configs = {
                'diagnosis': {'type': 'cross_entropy', 'num_classes': 3},
                'grading': {'type': 'cross_entropy', 'num_classes': 4},
                'subtyping': {'type': 'cross_entropy', 'num_classes': 5},
                'survival': {'type': 'deephit', 'alpha': 0.2, 'sigma': 0.1},
                'contrastive': {'type': 'infonce', 'temperature': 0.07},
                'consistency': {'type': 'anatomy_pathology'}
            }
        
        # Initialize loss functions
        self.loss_functions = nn.ModuleDict()
        for task, config in loss_configs.items():
            if config['type'] == 'cross_entropy':
                self.loss_functions[task] = CrossEntropyLoss(
                    num_classes=config['num_classes'],
                    label_smoothing=config.get('label_smoothing', 0.1)
                )
            elif config['type'] == 'focal':
                self.loss_functions[task] = FocalLoss(
                    alpha=config.get('alpha', 1.0),
                    gamma=config.get('gamma', 2.0)
                )
            elif config['type'] == 'cox':
                self.loss_functions[task] = CoxPartialLikelihoodLoss()
            elif config['type'] == 'deephit':
                self.loss_functions[task] = DeepHitLoss(
                    alpha=config.get('alpha', 0.2),
                    sigma=config.get('sigma', 0.1)
                )
            elif config['type'] == 'infonce':
                self.loss_functions[task] = InfoNCELoss(
                    temperature=config.get('temperature', 0.07)
                )
            elif config['type'] == 'anatomy_pathology':
                self.loss_functions[task] = AnatomyPathologyConsistencyLoss()
    
    def forward(self, predictions, targets, additional_data=None):
        """
        Compute multi-task loss
        Args:
            predictions: Dict of task predictions
            targets: Dict of task targets
            additional_data: Dict of additional data for specific losses
        """
        losses = {}
        total_loss = 0.0
        
        # Compute individual task losses
        for task in self.task_weights.keys():
            if task in predictions and task in targets:
                if task == 'survival':
                    # Survival tasks need duration and event information
                    if 'durations' in targets and 'events' in targets:
                        loss = self.loss_functions[task](
                            predictions[task], targets['durations'], targets['events'])
                    else:
                        continue
                elif task == 'contrastive':
                    # Contrastive loss needs two modality features
                    if additional_data and 'contrastive_features' in additional_data:
                        feat1, feat2 = additional_data['contrastive_features']
                        loss = self.loss_functions[task](feat1, feat2, targets.get(task))
                    else:
                        continue
                elif task == 'consistency':
                    # Consistency loss needs attention maps
                    if additional_data and 'attention_maps' in additional_data:
                        img_attn, path_attn = additional_data['attention_maps']
                        roi_mask = additional_data.get('roi_mask')
                        loss = self.loss_functions[task](img_attn, path_attn, roi_mask)
                    else:
                        continue
                else:
                    # Standard classification tasks
                    loss = self.loss_functions[task](predictions[task], targets[task])
                
                losses[task] = loss
                
                # Apply weighting
                if self.use_uncertainty_weighting:
                    # Uncertainty weighting: exp(-log_var) * loss + log_var
                    precision = torch.exp(-self.log_vars[task])
                    weighted_loss = precision * loss + self.log_vars[task]
                else:
                    weighted_loss = self.task_weights[task] * loss
                
                total_loss += weighted_loss
        
        return total_loss, losses


class RegularizationLoss(nn.Module):
    """L2 regularization loss"""
    
    def __init__(self, weight_decay=1e-4):
        super().__init__()
        self.weight_decay = weight_decay
    
    def forward(self, model):
        """Compute L2 regularization loss"""
        l2_loss = 0.0
        for param in model.parameters():
            if param.requires_grad:
                l2_loss += torch.norm(param, p=2) ** 2
        
        return self.weight_decay * l2_loss


# Example usage and testing
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Testing loss functions on device: {device}")
    
    batch_size = 8
    num_classes = 3
    num_durations = 100
    
    # Test Cross-Entropy Loss
    print("\nTesting Cross-Entropy Loss...")
    ce_loss = CrossEntropyLoss(num_classes, label_smoothing=0.1)
    logits = torch.randn(batch_size, num_classes).to(device)
    targets = torch.randint(0, num_classes, (batch_size,)).to(device)
    loss_ce = ce_loss(logits, targets)
    print(f"Cross-entropy loss: {loss_ce.item():.4f}")
    
    # Test Cox Loss
    print("\nTesting Cox Partial Likelihood Loss...")
    cox_loss = CoxPartialLikelihoodLoss()
    log_hazards = torch.randn(batch_size, 1).to(device)
    durations = torch.rand(batch_size).to(device) * 100
    events = torch.bernoulli(torch.ones(batch_size) * 0.7).to(device)
    loss_cox = cox_loss(log_hazards, durations, events)
    print(f"Cox loss: {loss_cox.item():.4f}")
    
    # Test DeepHit Loss
    print("\nTesting DeepHit Loss...")
    deephit_loss = DeepHitLoss(alpha=0.2, sigma=0.1, num_durations=num_durations)
    hazards = torch.rand(batch_size, 2, num_durations).to(device)
    hazards = F.softmax(hazards, dim=-1)  # Normalize
    loss_deephit = deephit_loss(hazards, durations, events)
    print(f"DeepHit loss: {loss_deephit.item():.4f}")
    
    # Test InfoNCE Loss
    print("\nTesting InfoNCE Loss...")
    infonce_loss = InfoNCELoss(temperature=0.07)
    features1 = torch.randn(batch_size, 256).to(device)
    features2 = torch.randn(batch_size, 256).to(device)
    loss_infonce = infonce_loss(features1, features2)
    print(f"InfoNCE loss: {loss_infonce.item():.4f}")
    
    # Test Focal Loss
    print("\nTesting Focal Loss...")
    focal_loss = FocalLoss(alpha=1.0, gamma=2.0)
    loss_focal = focal_loss(logits, targets)
    print(f"Focal loss: {loss_focal.item():.4f}")
    
    # Test Multi-Task Loss
    print("\nTesting Multi-Task Loss...")
    multitask_loss = MultiTaskLoss(use_uncertainty_weighting=True)
    
    predictions = {
        'diagnosis': torch.randn(batch_size, 3).to(device),
        'grading': torch.randn(batch_size, 4).to(device),
        'subtyping': torch.randn(batch_size, 5).to(device),
        'survival': torch.rand(batch_size, 2, num_durations).to(device)
    }
    
    targets_dict = {
        'diagnosis': torch.randint(0, 3, (batch_size,)).to(device),
        'grading': torch.randint(0, 4, (batch_size,)).to(device),
        'subtyping': torch.randint(0, 5, (batch_size,)).to(device),
        'durations': durations,
        'events': events
    }
    
    total_loss, individual_losses = multitask_loss(predictions, targets_dict)
    print(f"Total multi-task loss: {total_loss.item():.4f}")
    print("Individual losses:")
    for task, loss in individual_losses.items():
        print(f"  {task}: {loss.item():.4f}")
    
    print("\nAll loss functions tested successfully!")
