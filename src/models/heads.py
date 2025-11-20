"""
Multi-task heads for UroFusion-X
Implements diagnosis, grading, molecular subtyping, and survival prediction heads
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
import math


class ClassificationHead(nn.Module):
    """Generic classification head for diagnosis, grading, and subtyping"""
    
    def __init__(self, input_dim=512, num_classes=3, hidden_dim=256, 
                 dropout=0.2, use_batch_norm=True):
        super().__init__()
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        
        layers = []
        
        # First hidden layer
        layers.append(nn.Linear(input_dim, hidden_dim))
        if use_batch_norm:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        
        # Second hidden layer
        layers.append(nn.Linear(hidden_dim, hidden_dim))
        if use_batch_norm:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        
        # Output layer
        layers.append(nn.Linear(hidden_dim, num_classes))
        
        self.classifier = nn.Sequential(*layers)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using Xavier initialization"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0)
    
    def forward(self, x):
        """Forward pass"""
        logits = self.classifier(x)
        return logits


class SurvivalHead(nn.Module):
    """Survival prediction head with DeepSurv and DeepHit support"""
    
    def __init__(self, input_dim=512, hidden_dim=256, dropout=0.2,
                 use_deephit=True, num_durations=100, num_risks=1):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.use_deephit = use_deephit
        self.num_durations = num_durations
        self.num_risks = num_risks
        
        # Shared feature extraction
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        if use_deephit:
            # DeepHit: predict cause-specific hazards over discrete time intervals
            self.hazard_layers = nn.ModuleList([
                nn.Linear(hidden_dim, num_durations) for _ in range(num_risks)
            ])
        else:
            # DeepSurv: predict log hazard ratio (Cox model)
            self.risk_layer = nn.Linear(hidden_dim, 1)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.constant_(module.bias, 0)
    
    def forward(self, x):
        """Forward pass"""
        # Extract features
        features = self.feature_extractor(x)
        
        if self.use_deephit:
            # DeepHit: predict hazards for each risk and time interval
            hazards = []
            for hazard_layer in self.hazard_layers:
                hazard = hazard_layer(features)
                hazards.append(hazard)
            
            # Stack hazards: [batch_size, num_risks, num_durations]
            hazards = torch.stack(hazards, dim=1)
            
            # Apply softmax over time for each risk
            hazards = F.softmax(hazards, dim=-1)
            
            return hazards
        else:
            # DeepSurv: predict log hazard ratio
            log_hazard = self.risk_layer(features)
            return log_hazard


class MultiTaskHead(nn.Module):
    """Combined multi-task head for all prediction tasks"""
    
    def __init__(self, input_dim=512, 
                 diagnosis_classes=3, grading_classes=4, subtyping_classes=5,
                 hidden_dim=256, dropout=0.2, 
                 use_deephit=True, num_durations=100):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Task-specific heads
        self.diagnosis_head = ClassificationHead(
            input_dim, diagnosis_classes, hidden_dim, dropout)
        
        self.grading_head = ClassificationHead(
            input_dim, grading_classes, hidden_dim, dropout)
        
        self.subtyping_head = ClassificationHead(
            input_dim, subtyping_classes, hidden_dim, dropout)
        
        self.survival_head = SurvivalHead(
            input_dim, hidden_dim, dropout, use_deephit, num_durations)
        
        # Task-specific feature adaptation (optional)
        self.task_adapters = nn.ModuleDict({
            'diagnosis': nn.Sequential(
                nn.Linear(input_dim, input_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ),
            'grading': nn.Sequential(
                nn.Linear(input_dim, input_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ),
            'subtyping': nn.Sequential(
                nn.Linear(input_dim, input_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ),
            'survival': nn.Sequential(
                nn.Linear(input_dim, input_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
        })
    
    def forward(self, x, return_features=False):
        """
        Multi-task forward pass
        Args:
            x: Input features [batch_size, input_dim]
            return_features: Whether to return adapted features
        """
        outputs = {}
        adapted_features = {}
        
        # Adapt features for each task
        for task_name, adapter in self.task_adapters.items():
            adapted_features[task_name] = adapter(x)
        
        # Task-specific predictions
        outputs['diagnosis'] = self.diagnosis_head(adapted_features['diagnosis'])
        outputs['grading'] = self.grading_head(adapted_features['grading'])
        outputs['subtyping'] = self.subtyping_head(adapted_features['subtyping'])
        outputs['survival'] = self.survival_head(adapted_features['survival'])
        
        if return_features:
            return outputs, adapted_features
        else:
            return outputs


class UncertaintyHead(nn.Module):
    """Head for uncertainty estimation using Monte Carlo Dropout"""
    
    def __init__(self, input_dim=512, num_classes=3, hidden_dim=256,
                 dropout=0.5, num_samples=100):
        super().__init__()
        
        self.num_samples = num_samples
        self.dropout = dropout
        
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
    
    def forward(self, x, return_uncertainty=False):
        """Forward pass with optional uncertainty estimation"""
        if not return_uncertainty:
            return self.classifier(x)
        
        # Monte Carlo Dropout for uncertainty estimation
        self.train()  # Enable dropout
        
        predictions = []
        for _ in range(self.num_samples):
            pred = F.softmax(self.classifier(x), dim=-1)
            predictions.append(pred)
        
        predictions = torch.stack(predictions, dim=0)  # [num_samples, batch_size, num_classes]
        
        # Calculate mean and uncertainty
        mean_pred = torch.mean(predictions, dim=0)
        uncertainty = torch.var(predictions, dim=0)
        
        return mean_pred, uncertainty


class AttentionHead(nn.Module):
    """Attention-based head for interpretable predictions"""
    
    def __init__(self, input_dim=512, num_classes=3, hidden_dim=256,
                 num_attention_heads=8, dropout=0.1):
        super().__init__()
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        self.num_heads = num_attention_heads
        
        # Multi-head attention for feature importance
        self.attention = nn.MultiheadAttention(
            embed_dim=input_dim,
            num_heads=num_attention_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Classification layers
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
        
        # Learnable class queries
        self.class_queries = nn.Parameter(
            torch.randn(num_classes, input_dim) * 0.1)
    
    def forward(self, x):
        """Forward pass with attention"""
        batch_size = x.size(0)
        
        # Expand input for attention (treat as single token)
        x_expanded = x.unsqueeze(1)  # [batch_size, 1, input_dim]
        
        # Expand class queries for batch
        queries = self.class_queries.unsqueeze(0).expand(
            batch_size, -1, -1)  # [batch_size, num_classes, input_dim]
        
        # Apply attention
        attended_features, attention_weights = self.attention(
            queries, x_expanded, x_expanded)
        
        # Pool attended features
        pooled_features = torch.mean(attended_features, dim=1)  # [batch_size, input_dim]
        
        # Classification
        logits = self.classifier(pooled_features)
        
        # Store attention weights for visualization
        self.last_attention_weights = attention_weights
        
        return logits


class GradientReversalLayer(nn.Module):
    """Gradient Reversal Layer for domain adaptation"""
    
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha
    
    def forward(self, x):
        return GradientReversalFunction.apply(x, self.alpha)


class GradientReversalFunction(torch.autograd.Function):
    """Gradient Reversal Function"""
    
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)
    
    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None


class DomainAdversarialHead(nn.Module):
    """Domain adversarial head for center-invariant features"""
    
    def __init__(self, input_dim=512, num_centers=4, hidden_dim=256,
                 dropout=0.2, alpha=1.0):
        super().__init__()
        
        self.grl = GradientReversalLayer(alpha)
        
        self.domain_classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_centers)
        )
    
    def forward(self, x):
        """Forward pass with gradient reversal"""
        reversed_features = self.grl(x)
        domain_logits = self.domain_classifier(reversed_features)
        return domain_logits


class MetaLearningHead(nn.Module):
    """Meta-learning head for few-shot adaptation"""
    
    def __init__(self, input_dim=512, num_classes=3, hidden_dim=256,
                 meta_lr=0.01, num_updates=5):
        super().__init__()
        
        self.meta_lr = meta_lr
        self.num_updates = num_updates
        
        # Base classifier
        self.base_classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes)
        )
        
        # Meta parameters
        self.meta_params = list(self.base_classifier.parameters())
    
    def forward(self, x, support_x=None, support_y=None):
        """Forward pass with optional meta-learning"""
        if support_x is None or support_y is None:
            # Standard forward pass
            return self.base_classifier(x)
        
        # Meta-learning adaptation
        adapted_params = self.adapt(support_x, support_y)
        
        # Forward pass with adapted parameters
        return self.forward_with_params(x, adapted_params)
    
    def adapt(self, support_x, support_y):
        """Adapt parameters using support set"""
        adapted_params = [p.clone() for p in self.meta_params]
        
        for _ in range(self.num_updates):
            # Forward pass with current parameters
            logits = self.forward_with_params(support_x, adapted_params)
            loss = F.cross_entropy(logits, support_y)
            
            # Compute gradients
            grads = torch.autograd.grad(loss, adapted_params, create_graph=True)
            
            # Update parameters
            adapted_params = [p - self.meta_lr * g for p, g in zip(adapted_params, grads)]
        
        return adapted_params
    
    def forward_with_params(self, x, params):
        """Forward pass with specific parameters"""
        # Manual forward pass through network with given parameters
        # This is a simplified implementation
        x = F.linear(x, params[0], params[1])
        x = F.relu(x)
        x = F.linear(x, params[2], params[3])
        return x


# Example usage and testing
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Testing multi-task heads on device: {device}")
    
    batch_size = 8
    input_dim = 512
    
    # Create dummy input
    dummy_features = torch.randn(batch_size, input_dim).to(device)
    
    # Test individual classification heads
    print("\nTesting Classification Heads...")
    
    # Diagnosis head
    diagnosis_head = ClassificationHead(
        input_dim, num_classes=3, hidden_dim=256).to(device)
    diagnosis_logits = diagnosis_head(dummy_features)
    print(f"Diagnosis logits shape: {diagnosis_logits.shape}")
    
    # Grading head
    grading_head = ClassificationHead(
        input_dim, num_classes=4, hidden_dim=256).to(device)
    grading_logits = grading_head(dummy_features)
    print(f"Grading logits shape: {grading_logits.shape}")
    
    # Test survival head
    print("\nTesting Survival Head...")
    
    # DeepHit survival head
    deephit_head = SurvivalHead(
        input_dim, hidden_dim=256, use_deephit=True, num_durations=100).to(device)
    deephit_hazards = deephit_head(dummy_features)
    print(f"DeepHit hazards shape: {deephit_hazards.shape}")
    
    # DeepSurv survival head
    deepsurv_head = SurvivalHead(
        input_dim, hidden_dim=256, use_deephit=False).to(device)
    deepsurv_risk = deepsurv_head(dummy_features)
    print(f"DeepSurv risk shape: {deepsurv_risk.shape}")
    
    # Test multi-task head
    print("\nTesting Multi-Task Head...")
    multitask_head = MultiTaskHead(
        input_dim, diagnosis_classes=3, grading_classes=4, 
        subtyping_classes=5, use_deephit=True).to(device)
    
    multitask_outputs = multitask_head(dummy_features)
    print("Multi-task outputs:")
    for task, output in multitask_outputs.items():
        print(f"  {task}: {output.shape}")
    
    # Test uncertainty head
    print("\nTesting Uncertainty Head...")
    uncertainty_head = UncertaintyHead(
        input_dim, num_classes=3, num_samples=10).to(device)
    
    mean_pred, uncertainty = uncertainty_head(dummy_features, return_uncertainty=True)
    print(f"Mean prediction shape: {mean_pred.shape}")
    print(f"Uncertainty shape: {uncertainty.shape}")
    
    # Test attention head
    print("\nTesting Attention Head...")
    attention_head = AttentionHead(
        input_dim, num_classes=3, num_attention_heads=8).to(device)
    
    attention_logits = attention_head(dummy_features)
    print(f"Attention logits shape: {attention_logits.shape}")
    
    # Test domain adversarial head
    print("\nTesting Domain Adversarial Head...")
    domain_head = DomainAdversarialHead(
        input_dim, num_centers=4).to(device)
    
    domain_logits = domain_head(dummy_features)
    print(f"Domain logits shape: {domain_logits.shape}")
    
    print("\nAll heads tested successfully!")
    
    # Test parameter counts
    print(f"\nParameter counts:")
    print(f"Multi-task head: {sum(p.numel() for p in multitask_head.parameters()):,}")
    print(f"Uncertainty head: {sum(p.numel() for p in uncertainty_head.parameters()):,}")
    print(f"Attention head: {sum(p.numel() for p in attention_head.parameters()):,}")
    print(f"Domain adversarial head: {sum(p.numel() for p in domain_head.parameters()):,}")
