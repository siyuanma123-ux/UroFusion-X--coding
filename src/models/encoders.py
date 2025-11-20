"""
Modality-specific encoders for UroFusion-X
Implements 3D Swin-UNETR, Transformer MIL, Pathway GNN, and TabTransformer
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
import timm
from monai.networks.nets import SwinUNETR
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch
import math


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer models"""
    
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:x.size(0), :]


class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism"""
    
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.d_k)
    
    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        
        # Linear transformations
        Q = self.w_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model)
        
        output = self.w_o(context)
        
        return output, attn_weights


class SwinUNETR3D(nn.Module):
    """3D Swin-UNETR encoder for medical imaging with MAE pretraining support"""
    
    def __init__(self, img_size=[128, 128, 64], in_channels=1, out_channels=512,
                 feature_size=48, use_checkpoint=True, spatial_dims=3, 
                 pretrained=True, mae_pretrain=True):
        super().__init__()
        
        self.img_size = img_size
        self.out_channels = out_channels
        self.mae_pretrain = mae_pretrain
        
        # Initialize Swin-UNETR backbone
        self.swin_unetr = SwinUNETR(
            img_size=img_size,
            in_channels=in_channels,
            out_channels=out_channels,
            feature_size=feature_size,
            use_checkpoint=use_checkpoint,
            spatial_dims=spatial_dims
        )
        
        # Global average pooling for feature extraction
        self.global_pool = nn.AdaptiveAvgPool3d(1)
        
        # Feature projection
        self.feature_proj = nn.Sequential(
            nn.Linear(out_channels, out_channels),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(out_channels, out_channels)
        )
        
        # MAE decoder for pretraining (optional)
        if mae_pretrain:
            self.mae_decoder = self._build_mae_decoder()
            self.mask_token = nn.Parameter(torch.zeros(1, 1, feature_size))
    
    def _build_mae_decoder(self):
        """Build MAE decoder for pretraining"""
        decoder_layers = []
        decoder_layers.append(nn.ConvTranspose3d(self.out_channels, 256, 4, 2, 1))
        decoder_layers.append(nn.BatchNorm3d(256))
        decoder_layers.append(nn.ReLU())
        
        decoder_layers.append(nn.ConvTranspose3d(256, 128, 4, 2, 1))
        decoder_layers.append(nn.BatchNorm3d(128))
        decoder_layers.append(nn.ReLU())
        
        decoder_layers.append(nn.ConvTranspose3d(128, 64, 4, 2, 1))
        decoder_layers.append(nn.BatchNorm3d(64))
        decoder_layers.append(nn.ReLU())
        
        decoder_layers.append(nn.Conv3d(64, 1, 3, 1, 1))
        
        return nn.Sequential(*decoder_layers)
    
    def random_masking(self, x, mask_ratio=0.75):
        """Random masking for MAE pretraining"""
        N, C, H, W, D = x.shape
        len_keep = int(H * W * D * (1 - mask_ratio))
        
        noise = torch.rand(N, H * W * D, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        
        ids_keep = ids_shuffle[:, :len_keep]
        
        return ids_keep, ids_restore
    
    def forward(self, x, mask_ratio=0.0):
        """Forward pass with optional MAE masking"""
        batch_size = x.size(0)
        
        if self.training and mask_ratio > 0 and self.mae_pretrain:
            # MAE pretraining mode
            ids_keep, ids_restore = self.random_masking(x, mask_ratio)
            
            # Apply masking (simplified - in practice would mask patches)
            x_masked = x.clone()
            
            # Extract features
            features = self.swin_unetr.swinViT(x_masked)
            
            # Reconstruct
            if hasattr(self, 'mae_decoder'):
                reconstructed = self.mae_decoder(features[-1])
                return features[-1], reconstructed, ids_restore
        
        # Regular forward pass
        hidden_states_out = self.swin_unetr.swinViT(x, normalize=True)
        
        # Use the last hidden state
        features = hidden_states_out[-1]  # Shape: [B, C, H, W, D]
        
        # Global pooling
        pooled_features = self.global_pool(features).squeeze(-1).squeeze(-1).squeeze(-1)
        
        # Feature projection
        output_features = self.feature_proj(pooled_features)
        
        return output_features


class TransformerMIL(nn.Module):
    """Transformer-based Multiple Instance Learning for WSI"""
    
    def __init__(self, patch_encoder='vit_small_patch16_224', patch_dim=384,
                 hidden_dim=512, num_heads=8, num_layers=4, dropout=0.1,
                 attention_pooling=True, max_patches=1000):
        super().__init__()
        
        self.patch_dim = patch_dim
        self.hidden_dim = hidden_dim
        self.attention_pooling = attention_pooling
        self.max_patches = max_patches
        
        # Patch encoder (pretrained ViT)
        if patch_encoder.startswith('vit'):
            self.patch_encoder = timm.create_model(
                patch_encoder, pretrained=True, num_classes=0)
            # Get the feature dimension from the model
            self.patch_feature_dim = self.patch_encoder.num_features
        else:
            # Simple CNN patch encoder as fallback
            self.patch_encoder = nn.Sequential(
                nn.Conv2d(3, 64, 7, 2, 3),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(64, patch_dim)
            )
            self.patch_feature_dim = patch_dim
        
        # Projection to hidden dimension
        self.patch_proj = nn.Linear(self.patch_feature_dim, hidden_dim)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(hidden_dim, max_patches)
        
        # Transformer layers
        transformer_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            transformer_layer, num_layers=num_layers)
        
        # Attention pooling
        if attention_pooling:
            self.attention_pool = nn.Sequential(
                nn.Linear(hidden_dim, 128),
                nn.Tanh(),
                nn.Linear(128, 1)
            )
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )
    
    def forward(self, patches):
        """
        Forward pass for MIL
        Args:
            patches: Tensor of shape [batch_size, num_patches, channels, height, width]
        """
        batch_size, num_patches = patches.shape[:2]
        
        # Reshape for patch encoding
        patches_flat = patches.view(-1, *patches.shape[2:])  # [B*N, C, H, W]
        
        # Extract patch features
        with torch.no_grad() if hasattr(self.patch_encoder, 'eval') else torch.enable_grad():
            patch_features = self.patch_encoder(patches_flat)  # [B*N, patch_dim]
        
        # Reshape back
        patch_features = patch_features.view(batch_size, num_patches, -1)
        
        # Project to hidden dimension
        patch_features = self.patch_proj(patch_features)
        
        # Add positional encoding
        patch_features = patch_features.transpose(0, 1)  # [N, B, hidden_dim]
        patch_features = self.pos_encoding(patch_features)
        patch_features = patch_features.transpose(0, 1)  # [B, N, hidden_dim]
        
        # Create attention mask (in case of variable number of patches)
        attn_mask = torch.ones(batch_size, num_patches, device=patches.device)
        
        # Transformer encoding
        encoded_features = self.transformer(
            patch_features, src_key_padding_mask=(attn_mask == 0))
        
        # Attention pooling or mean pooling
        if self.attention_pooling:
            attention_weights = self.attention_pool(encoded_features)  # [B, N, 1]
            attention_weights = F.softmax(attention_weights, dim=1)
            
            # Weighted sum
            pooled_features = torch.sum(
                encoded_features * attention_weights, dim=1)  # [B, hidden_dim]
            
            # Store attention weights for visualization
            self.last_attention_weights = attention_weights
        else:
            # Mean pooling
            pooled_features = torch.mean(encoded_features, dim=1)
        
        # Output projection
        output_features = self.output_proj(pooled_features)
        
        return output_features


class PathwayGNN(nn.Module):
    """Graph Neural Network for genomics data using biological pathways"""
    
    def __init__(self, input_dim=2000, hidden_dim=256, num_layers=3,
                 gnn_type='gcn', dropout=0.2, pathway_aggregation='attention'):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.gnn_type = gnn_type.lower()
        self.pathway_aggregation = pathway_aggregation
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # GNN layers
        self.gnn_layers = nn.ModuleList()
        
        for i in range(num_layers):
            if self.gnn_type == 'gcn':
                layer = GCNConv(hidden_dim, hidden_dim)
            elif self.gnn_type == 'gat':
                layer = GATConv(hidden_dim, hidden_dim // 8, heads=8, dropout=dropout)
            else:
                raise ValueError(f"Unsupported GNN type: {gnn_type}")
            
            self.gnn_layers.append(layer)
        
        # Batch normalization and dropout
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)
        ])
        self.dropouts = nn.ModuleList([
            nn.Dropout(dropout) for _ in range(num_layers)
        ])
        
        # Pathway-level aggregation
        if pathway_aggregation == 'attention':
            self.pathway_attention = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 1)
            )
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )
    
    def create_batch_data(self, gene_features, adjacency_matrices):
        """Create batch of graph data for PyTorch Geometric"""
        batch_data = []
        
        for i in range(gene_features.size(0)):
            # Get adjacency matrix for this sample
            adj_matrix = adjacency_matrices[i] if len(adjacency_matrices.shape) == 3 else adjacency_matrices
            
            # Create edge index from adjacency matrix
            edge_index = torch.nonzero(adj_matrix, as_tuple=False).t()
            
            # Create graph data
            data = Data(
                x=gene_features[i].t(),  # [num_genes, feature_dim]
                edge_index=edge_index
            )
            batch_data.append(data)
        
        return Batch.from_data_list(batch_data)
    
    def forward(self, gene_features, adjacency_matrix):
        """
        Forward pass for pathway GNN
        Args:
            gene_features: [batch_size, num_genes, 1] or [batch_size, num_genes]
            adjacency_matrix: [num_genes, num_genes] or [batch_size, num_genes, num_genes]
        """
        batch_size = gene_features.size(0)
        num_genes = gene_features.size(1)
        
        # Ensure gene_features has the right shape
        if len(gene_features.shape) == 2:
            gene_features = gene_features.unsqueeze(-1)  # Add feature dimension
        
        # Project input features
        gene_features_proj = self.input_proj(gene_features)  # [B, num_genes, hidden_dim]
        
        # Handle different adjacency matrix shapes
        if len(adjacency_matrix.shape) == 2:
            adjacency_matrix = adjacency_matrix.unsqueeze(0).repeat(batch_size, 1, 1)
        
        # Process each sample in the batch
        batch_outputs = []
        
        for i in range(batch_size):
            # Get features for this sample
            x = gene_features_proj[i]  # [num_genes, hidden_dim]
            
            # Create edge index from adjacency matrix
            adj = adjacency_matrix[i]
            edge_index = torch.nonzero(adj, as_tuple=False).t().contiguous()
            
            # Apply GNN layers
            for layer_idx, (gnn_layer, bn, dropout) in enumerate(
                zip(self.gnn_layers, self.batch_norms, self.dropouts)):
                
                if self.gnn_type == 'gcn':
                    x = gnn_layer(x, edge_index)
                elif self.gnn_type == 'gat':
                    x = gnn_layer(x, edge_index)
                
                x = bn(x)
                x = F.relu(x)
                x = dropout(x)
            
            # Aggregate node features to graph-level representation
            if self.pathway_aggregation == 'attention':
                # Attention-based aggregation
                attention_weights = self.pathway_attention(x)  # [num_genes, 1]
                attention_weights = F.softmax(attention_weights, dim=0)
                graph_features = torch.sum(x * attention_weights, dim=0)  # [hidden_dim]
            elif self.pathway_aggregation == 'mean':
                graph_features = torch.mean(x, dim=0)
            elif self.pathway_aggregation == 'max':
                graph_features = torch.max(x, dim=0)[0]
            else:
                # Sum aggregation
                graph_features = torch.sum(x, dim=0)
            
            batch_outputs.append(graph_features)
        
        # Stack batch outputs
        batch_features = torch.stack(batch_outputs, dim=0)  # [batch_size, hidden_dim]
        
        # Output projection
        output_features = self.output_proj(batch_features)
        
        return output_features


class TabTransformer(nn.Module):
    """TabTransformer for laboratory/clinical data"""
    
    def __init__(self, input_dim=50, hidden_dim=128, num_heads=4,
                 num_layers=3, dropout=0.1):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # Positional encoding for features
        self.pos_encoding = PositionalEncoding(hidden_dim, input_dim)
        
        # Transformer layers
        transformer_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            transformer_layer, num_layers=num_layers)
        
        # Feature attention for aggregation
        self.feature_attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )
    
    def forward(self, x):
        """
        Forward pass for TabTransformer
        Args:
            x: [batch_size, num_features]
        """
        batch_size, num_features = x.shape
        
        # Reshape to treat each feature as a token
        x = x.unsqueeze(-1)  # [batch_size, num_features, 1]
        
        # Project to hidden dimension
        x = self.input_proj(x)  # [batch_size, num_features, hidden_dim]
        
        # Add positional encoding
        x = x.transpose(0, 1)  # [num_features, batch_size, hidden_dim]
        x = self.pos_encoding(x)
        x = x.transpose(0, 1)  # [batch_size, num_features, hidden_dim]
        
        # Transformer encoding
        encoded_features = self.transformer(x)  # [batch_size, num_features, hidden_dim]
        
        # Feature-wise attention pooling
        attention_weights = self.feature_attention(encoded_features)  # [batch_size, num_features, 1]
        attention_weights = F.softmax(attention_weights, dim=1)
        
        # Weighted aggregation
        pooled_features = torch.sum(
            encoded_features * attention_weights, dim=1)  # [batch_size, hidden_dim]
        
        # Output projection
        output_features = self.output_proj(pooled_features)
        
        return output_features


# Example usage and testing
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Testing encoders on device: {device}")
    
    # Test 3D Swin-UNETR
    print("\nTesting 3D Swin-UNETR...")
    swin_encoder = SwinUNETR3D(
        img_size=[128, 128, 64],
        in_channels=1,
        out_channels=512
    ).to(device)
    
    dummy_ct = torch.randn(2, 1, 128, 128, 64).to(device)
    ct_features = swin_encoder(dummy_ct)
    print(f"CT features shape: {ct_features.shape}")
    
    # Test Transformer MIL
    print("\nTesting Transformer MIL...")
    mil_encoder = TransformerMIL(
        patch_dim=384,
        hidden_dim=512,
        num_heads=8,
        num_layers=4
    ).to(device)
    
    dummy_patches = torch.randn(2, 100, 3, 224, 224).to(device)
    wsi_features = mil_encoder(dummy_patches)
    print(f"WSI features shape: {wsi_features.shape}")
    
    # Test Pathway GNN
    print("\nTesting Pathway GNN...")
    gnn_encoder = PathwayGNN(
        input_dim=2000,
        hidden_dim=256,
        num_layers=3
    ).to(device)
    
    dummy_genes = torch.randn(2, 2000).to(device)
    dummy_adjacency = torch.randint(0, 2, (2000, 2000)).float().to(device)
    genomics_features = gnn_encoder(dummy_genes, dummy_adjacency)
    print(f"Genomics features shape: {genomics_features.shape}")
    
    # Test TabTransformer
    print("\nTesting TabTransformer...")
    tab_encoder = TabTransformer(
        input_dim=50,
        hidden_dim=128,
        num_heads=4
    ).to(device)
    
    dummy_lab = torch.randn(2, 50).to(device)
    lab_features = tab_encoder(dummy_lab)
    print(f"Lab features shape: {lab_features.shape}")
    
    print("\nAll encoders tested successfully!")
    
    # Test parameter counts
    print(f"\nParameter counts:")
    print(f"Swin-UNETR: {sum(p.numel() for p in swin_encoder.parameters()):,}")
    print(f"Transformer MIL: {sum(p.numel() for p in mil_encoder.parameters()):,}")
    print(f"Pathway GNN: {sum(p.numel() for p in gnn_encoder.parameters()):,}")
    print(f"TabTransformer: {sum(p.numel() for p in tab_encoder.parameters()):,}")
