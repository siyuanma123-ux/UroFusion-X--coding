"""
Fusion modules for UroFusion-X
Implements cross-modal co-attention and gated Product-of-Experts fusion
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from einops import rearrange, repeat
import math


class CrossModalAttention(nn.Module):
    """Cross-modal co-attention mechanism for multimodal fusion"""
    
    def __init__(self, d_model, num_heads=8, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.scale = math.sqrt(self.d_k)
        
        # Query, Key, Value projections for each modality
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        
        # Output projection
        self.w_o = nn.Linear(d_model, d_model)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(d_model)
    
    def forward(self, query_modality, key_value_modality, mask=None):
        """
        Cross-modal attention between two modalities
        Args:
            query_modality: [batch_size, seq_len_q, d_model]
            key_value_modality: [batch_size, seq_len_kv, d_model]
            mask: Optional attention mask
        """
        batch_size = query_modality.size(0)
        seq_len_q = query_modality.size(1)
        seq_len_kv = key_value_modality.size(1)
        
        # Linear transformations
        Q = self.w_q(query_modality).view(
            batch_size, seq_len_q, self.num_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key_value_modality).view(
            batch_size, seq_len_kv, self.num_heads, self.d_k).transpose(1, 2)
        V = self.w_v(key_value_modality).view(
            batch_size, seq_len_kv, self.num_heads, self.d_k).transpose(1, 2)
        
        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # Apply softmax
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        context = torch.matmul(attn_weights, V)
        
        # Concatenate heads
        context = context.transpose(1, 2).contiguous().view(
            batch_size, seq_len_q, self.d_model)
        
        # Output projection
        output = self.w_o(context)
        
        # Residual connection and layer norm
        output = self.layer_norm(output + query_modality)
        
        return output, attn_weights


class MultiModalCoAttention(nn.Module):
    """Multi-modal co-attention for all modality pairs"""
    
    def __init__(self, modality_dims, fusion_dim=512, num_heads=8, dropout=0.1):
        super().__init__()
        
        self.modality_names = ['imaging', 'wsi', 'genomics', 'lab']
        self.modality_dims = modality_dims
        self.fusion_dim = fusion_dim
        
        # Project all modalities to same dimension
        self.modality_projections = nn.ModuleDict({
            name: nn.Linear(dim, fusion_dim) 
            for name, dim in zip(self.modality_names, modality_dims)
        })
        
        # Cross-attention modules for all pairs
        self.cross_attentions = nn.ModuleDict()
        for i, name1 in enumerate(self.modality_names):
            for j, name2 in enumerate(self.modality_names):
                if i != j:
                    self.cross_attentions[f"{name1}_to_{name2}"] = CrossModalAttention(
                        fusion_dim, num_heads, dropout)
        
        # Self-attention for each modality
        self.self_attentions = nn.ModuleDict({
            name: CrossModalAttention(fusion_dim, num_heads, dropout)
            for name in self.modality_names
        })
        
        # Feature refinement
        self.feature_refinement = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(fusion_dim, fusion_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(fusion_dim, fusion_dim)
            ) for name in self.modality_names
        })
    
    def forward(self, modality_features, modality_masks=None):
        """
        Multi-modal co-attention
        Args:
            modality_features: Dict with keys ['imaging', 'wsi', 'genomics', 'lab']
                               Each value has shape [batch_size, feature_dim]
            modality_masks: Dict indicating which modalities are available
        """
        batch_size = list(modality_features.values())[0].size(0)
        
        # Project all modalities to fusion dimension and add sequence dimension
        projected_features = {}
        for name in self.modality_names:
            if name in modality_features:
                # Add sequence dimension (treating each modality as a single token)
                feat = modality_features[name].unsqueeze(1)  # [B, 1, dim]
                projected_features[name] = self.modality_projections[name](feat)
            else:
                # Create zero features for missing modalities
                projected_features[name] = torch.zeros(
                    batch_size, 1, self.fusion_dim, 
                    device=list(modality_features.values())[0].device)
        
        # Apply self-attention to each modality
        self_attended_features = {}
        for name in self.modality_names:
            self_attended_features[name], _ = self.self_attentions[name](
                projected_features[name], projected_features[name])
        
        # Apply cross-attention between all modality pairs
        cross_attended_features = {name: [] for name in self.modality_names}
        
        for name1 in self.modality_names:
            for name2 in self.modality_names:
                if name1 != name2:
                    cross_attn_key = f"{name1}_to_{name2}"
                    attended_feat, attn_weights = self.cross_attentions[cross_attn_key](
                        self_attended_features[name1],  # Query
                        self_attended_features[name2]   # Key, Value
                    )
                    cross_attended_features[name1].append(attended_feat)
        
        # Aggregate cross-attention outputs
        aggregated_features = {}
        for name in self.modality_names:
            if cross_attended_features[name]:
                # Mean of all cross-attention outputs
                cross_feat = torch.stack(cross_attended_features[name], dim=0).mean(dim=0)
                # Combine with self-attention
                combined_feat = self_attended_features[name] + cross_feat
            else:
                combined_feat = self_attended_features[name]
            
            # Feature refinement
            refined_feat = self.feature_refinement[name](combined_feat)
            aggregated_features[name] = refined_feat.squeeze(1)  # Remove sequence dim
        
        return aggregated_features


class GatedProductOfExperts(nn.Module):
    """Gated Product-of-Experts fusion with modality masks"""
    
    def __init__(self, modality_dims, fusion_dim=512, gating_mechanism='sigmoid',
                 dropout=0.1, use_temperature=True):
        super().__init__()
        
        self.modality_names = ['imaging', 'wsi', 'genomics', 'lab']
        self.modality_dims = modality_dims
        self.fusion_dim = fusion_dim
        self.gating_mechanism = gating_mechanism
        self.use_temperature = use_temperature
        
        # Expert networks for each modality
        self.experts = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(dim, fusion_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(fusion_dim, fusion_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(fusion_dim, fusion_dim)
            ) for name, dim in zip(self.modality_names, modality_dims)
        })
        
        # Gating networks
        self.gates = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(dim, fusion_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(fusion_dim // 2, 1)
            ) for name, dim in zip(self.modality_names, modality_dims)
        })
        
        # Temperature parameter for gating
        if use_temperature:
            self.temperature = nn.Parameter(torch.ones(1))
        
        # Final fusion layer
        self.fusion_layer = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim)
        )
        
        # Modality importance weights (learnable)
        self.modality_importance = nn.Parameter(
            torch.ones(len(self.modality_names)) / len(self.modality_names))
    
    def forward(self, modality_features, modality_masks=None):
        """
        Gated Product-of-Experts fusion
        Args:
            modality_features: Dict with modality features
            modality_masks: Dict indicating available modalities
        """
        batch_size = list(modality_features.values())[0].size(0)
        device = list(modality_features.values())[0].device
        
        # Get expert outputs and gates
        expert_outputs = {}
        gate_values = {}
        
        for i, name in enumerate(self.modality_names):
            if name in modality_features and modality_features[name] is not None:
                # Expert output
                expert_outputs[name] = self.experts[name](modality_features[name])
                
                # Gate value
                gate_logit = self.gates[name](modality_features[name])
                
                if self.gating_mechanism == 'sigmoid':
                    gate_values[name] = torch.sigmoid(gate_logit)
                elif self.gating_mechanism == 'softmax':
                    gate_values[name] = gate_logit  # Will apply softmax later
                elif self.gating_mechanism == 'tanh':
                    gate_values[name] = torch.tanh(gate_logit)
                else:
                    gate_values[name] = gate_logit
            else:
                # Missing modality - zero output and gate
                expert_outputs[name] = torch.zeros(
                    batch_size, self.fusion_dim, device=device)
                gate_values[name] = torch.zeros(batch_size, 1, device=device)
        
        # Apply modality masks if provided
        if modality_masks is not None:
            for name in self.modality_names:
                if name in modality_masks:
                    mask = modality_masks[name].unsqueeze(-1)  # [B, 1]
                    expert_outputs[name] = expert_outputs[name] * mask
                    gate_values[name] = gate_values[name] * mask
        
        # Normalize gates across modalities
        if self.gating_mechanism == 'softmax':
            # Stack gate values and apply softmax
            gate_stack = torch.stack([gate_values[name] for name in self.modality_names], dim=1)
            if self.use_temperature:
                gate_stack = gate_stack / self.temperature
            gate_probs = F.softmax(gate_stack, dim=1)
            
            # Unstack back to dictionary
            for i, name in enumerate(self.modality_names):
                gate_values[name] = gate_probs[:, i:i+1]
        
        # Weighted combination of expert outputs
        fused_features = torch.zeros(batch_size, self.fusion_dim, device=device)
        total_weight = torch.zeros(batch_size, 1, device=device)
        
        for i, name in enumerate(self.modality_names):
            # Combine gate value with learned modality importance
            combined_weight = gate_values[name] * self.modality_importance[i]
            
            fused_features += expert_outputs[name] * combined_weight
            total_weight += combined_weight
        
        # Normalize by total weight to handle missing modalities
        total_weight = torch.clamp(total_weight, min=1e-8)
        fused_features = fused_features / total_weight
        
        # Final fusion layer
        output = self.fusion_layer(fused_features)
        
        # Store gate values for analysis
        self.last_gate_values = gate_values
        
        return output


class UroFusionModule(nn.Module):
    """Complete fusion module combining co-attention and gated PoE"""
    
    def __init__(self, modality_dims, fusion_dim=512, num_heads=8, 
                 dropout=0.1, use_co_attention=True, gating_mechanism='sigmoid'):
        super().__init__()
        
        self.modality_dims = modality_dims
        self.fusion_dim = fusion_dim
        self.use_co_attention = use_co_attention
        
        # Co-attention module
        if use_co_attention:
            self.co_attention = MultiModalCoAttention(
                modality_dims, fusion_dim, num_heads, dropout)
            # Update dimensions after co-attention (all become fusion_dim)
            co_attn_dims = [fusion_dim] * len(modality_dims)
        else:
            co_attn_dims = modality_dims
        
        # Gated Product-of-Experts
        self.gated_poe = GatedProductOfExperts(
            co_attn_dims, fusion_dim, gating_mechanism, dropout)
        
        # Final output projection
        self.output_projection = nn.Sequential(
            nn.LayerNorm(fusion_dim),
            nn.Linear(fusion_dim, fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, fusion_dim)
        )
    
    def forward(self, modality_features, modality_masks=None):
        """
        Complete fusion forward pass
        Args:
            modality_features: Dict with modality features
            modality_masks: Dict indicating available modalities
        """
        # Apply co-attention if enabled
        if self.use_co_attention:
            co_attended_features = self.co_attention(modality_features, modality_masks)
        else:
            co_attended_features = modality_features
        
        # Apply gated Product-of-Experts
        fused_features = self.gated_poe(co_attended_features, modality_masks)
        
        # Final output projection
        output = self.output_projection(fused_features)
        
        return output


class ModalityDropout(nn.Module):
    """Modality dropout for robust training"""
    
    def __init__(self, modality_names, dropout_prob=0.3, 
                 curriculum_dropout=True):
        super().__init__()
        self.modality_names = modality_names
        self.dropout_prob = dropout_prob
        self.curriculum_dropout = curriculum_dropout
        self.training_step = 0
    
    def forward(self, modality_features, modality_masks=None):
        """Apply modality dropout during training"""
        if not self.training:
            return modality_features, modality_masks
        
        # Calculate current dropout probability with curriculum
        if self.curriculum_dropout:
            # Start with high dropout, gradually decrease
            current_dropout = self.dropout_prob * (1.0 - min(self.training_step / 10000, 0.8))
        else:
            current_dropout = self.dropout_prob
        
        # Create new masks
        new_features = {}
        new_masks = {} if modality_masks is not None else None
        
        for name in self.modality_names:
            if name in modality_features:
                # Randomly dropout modalities
                if torch.rand(1).item() < current_dropout:
                    # Dropout this modality
                    new_features[name] = None
                    if new_masks is not None:
                        new_masks[name] = torch.zeros_like(modality_masks.get(name, 
                            torch.ones(modality_features[name].size(0))))
                else:
                    new_features[name] = modality_features[name]
                    if new_masks is not None:
                        new_masks[name] = modality_masks.get(name,
                            torch.ones(modality_features[name].size(0)))
        
        self.training_step += 1
        
        return new_features, new_masks


# Example usage and testing
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Testing fusion modules on device: {device}")
    
    # Create dummy modality features
    batch_size = 4
    modality_features = {
        'imaging': torch.randn(batch_size, 512).to(device),
        'wsi': torch.randn(batch_size, 512).to(device),
        'genomics': torch.randn(batch_size, 256).to(device),
        'lab': torch.randn(batch_size, 128).to(device)
    }
    
    modality_dims = [512, 512, 256, 128]
    
    # Test Cross-modal Attention
    print("\nTesting Cross-modal Co-attention...")
    co_attention = MultiModalCoAttention(
        modality_dims, fusion_dim=512, num_heads=8).to(device)
    
    co_attended = co_attention(modality_features)
    print(f"Co-attended features shapes:")
    for name, feat in co_attended.items():
        print(f"  {name}: {feat.shape}")
    
    # Test Gated Product-of-Experts
    print("\nTesting Gated Product-of-Experts...")
    gated_poe = GatedProductOfExperts(
        modality_dims, fusion_dim=512, gating_mechanism='sigmoid').to(device)
    
    poe_output = gated_poe(modality_features)
    print(f"PoE output shape: {poe_output.shape}")
    
    # Test complete fusion module
    print("\nTesting Complete Fusion Module...")
    fusion_module = UroFusionModule(
        modality_dims, fusion_dim=512, use_co_attention=True).to(device)
    
    fused_output = fusion_module(modality_features)
    print(f"Fused output shape: {fused_output.shape}")
    
    # Test with missing modalities
    print("\nTesting with missing modalities...")
    missing_features = {
        'imaging': torch.randn(batch_size, 512).to(device),
        'wsi': None,  # Missing WSI
        'genomics': torch.randn(batch_size, 256).to(device),
        'lab': None   # Missing lab data
    }
    
    missing_masks = {
        'imaging': torch.ones(batch_size).to(device),
        'wsi': torch.zeros(batch_size).to(device),
        'genomics': torch.ones(batch_size).to(device),
        'lab': torch.zeros(batch_size).to(device)
    }
    
    # Remove None values for testing
    clean_features = {k: v for k, v in missing_features.items() if v is not None}
    
    fused_missing = fusion_module(clean_features, missing_masks)
    print(f"Fused output with missing modalities shape: {fused_missing.shape}")
    
    # Test modality dropout
    print("\nTesting Modality Dropout...")
    modality_dropout = ModalityDropout(
        ['imaging', 'wsi', 'genomics', 'lab'], dropout_prob=0.5).to(device)
    
    modality_dropout.train()
    dropped_features, dropped_masks = modality_dropout(modality_features)
    print(f"Features after dropout:")
    for name, feat in dropped_features.items():
        if feat is not None:
            print(f"  {name}: {feat.shape}")
        else:
            print(f"  {name}: None (dropped)")
    
    print("\nAll fusion modules tested successfully!")
    
    # Test parameter counts
    print(f"\nParameter counts:")
    print(f"Co-attention: {sum(p.numel() for p in co_attention.parameters()):,}")
    print(f"Gated PoE: {sum(p.numel() for p in gated_poe.parameters()):,}")
    print(f"Complete Fusion: {sum(p.numel() for p in fusion_module.parameters()):,}")
