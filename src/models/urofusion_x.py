"""
UroFusion-X: Complete multimodal deep learning model
Combines all encoders, fusion, and heads into a unified architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any

from .encoders import SwinUNETR3D, TransformerMIL, PathwayGNN, TabTransformer
from .fusion import UroFusionModule
from .heads import MultiTaskHead


class UroFusionX(nn.Module):
    """
    Complete UroFusion-X model architecture
    
    A unified multimodal deep learning framework for robust diagnosis, 
    subtyping, and prognosis of urological cancers.
    """
    
    def __init__(self, config):
        super().__init__()
        
        self.config = config
        self.model_config = config.model
        
        # Initialize modality-specific encoders
        self._init_encoders()
        
        # Initialize fusion module
        self._init_fusion()
        
        # Initialize multi-task heads
        self._init_heads()
        
        # Store modality dimensions for reference
        self.modality_dims = [
            self.model_config.imaging_encoder.out_channels,
            self.model_config.wsi_encoder.hidden_dim,
            self.model_config.genomics_encoder.hidden_dim,
            self.model_config.lab_encoder.hidden_dim
        ]
        
        print(f"UroFusion-X initialized with {self.count_parameters():,} parameters")
    
    def _init_encoders(self):
        """Initialize modality-specific encoders"""
        
        # Imaging encoder (3D Swin-UNETR for CT/MRI)
        self.imaging_encoder = SwinUNETR3D(
            img_size=self.model_config.imaging_encoder.img_size,
            in_channels=self.model_config.imaging_encoder.in_channels,
            out_channels=self.model_config.imaging_encoder.out_channels,
            feature_size=self.model_config.imaging_encoder.feature_size,
            use_checkpoint=self.model_config.imaging_encoder.use_checkpoint,
            spatial_dims=self.model_config.imaging_encoder.spatial_dims,
            pretrained=self.model_config.imaging_encoder.pretrained,
            mae_pretrain=self.model_config.imaging_encoder.mae_pretrain
        )
        
        # WSI encoder (Transformer MIL)
        self.wsi_encoder = TransformerMIL(
            patch_encoder=self.model_config.wsi_encoder.patch_encoder,
            patch_dim=self.model_config.wsi_encoder.patch_dim,
            hidden_dim=self.model_config.wsi_encoder.hidden_dim,
            num_heads=self.model_config.wsi_encoder.num_heads,
            num_layers=self.model_config.wsi_encoder.num_layers,
            dropout=self.model_config.wsi_encoder.dropout,
            attention_pooling=self.model_config.wsi_encoder.attention_pooling
        )
        
        # Genomics encoder (Pathway GNN)
        self.genomics_encoder = PathwayGNN(
            input_dim=self.model_config.genomics_encoder.input_dim,
            hidden_dim=self.model_config.genomics_encoder.hidden_dim,
            num_layers=self.model_config.genomics_encoder.num_layers,
            gnn_type=self.model_config.genomics_encoder.gnn_type,
            dropout=self.model_config.genomics_encoder.dropout,
            pathway_aggregation=self.model_config.genomics_encoder.pathway_aggregation
        )
        
        # Lab data encoder (TabTransformer)
        self.lab_encoder = TabTransformer(
            input_dim=self.model_config.lab_encoder.input_dim,
            hidden_dim=self.model_config.lab_encoder.hidden_dim,
            num_heads=self.model_config.lab_encoder.num_heads,
            num_layers=self.model_config.lab_encoder.num_layers,
            dropout=self.model_config.lab_encoder.dropout
        )
    
    def _init_fusion(self):
        """Initialize fusion module"""
        self.fusion_module = UroFusionModule(
            modality_dims=self.modality_dims,
            fusion_dim=self.model_config.fusion.fusion_dim,
            num_heads=self.model_config.fusion.num_heads,
            dropout=self.model_config.fusion.dropout,
            use_co_attention=self.model_config.fusion.use_co_attention,
            gating_mechanism=self.model_config.fusion.gating_mechanism
        )
    
    def _init_heads(self):
        """Initialize multi-task heads"""
        self.multitask_head = MultiTaskHead(
            input_dim=self.model_config.fusion.fusion_dim,
            diagnosis_classes=self.model_config.heads.diagnosis.num_classes,
            grading_classes=self.model_config.heads.grading.num_classes,
            subtyping_classes=self.model_config.heads.subtyping.num_classes,
            hidden_dim=self.model_config.heads.diagnosis.hidden_dim,
            dropout=self.model_config.heads.diagnosis.dropout,
            use_deephit=self.model_config.heads.survival.use_deephit,
            num_durations=self.model_config.heads.survival.num_durations
        )
    
    def forward(self, modality_data, modality_masks=None, gene_adjacency=None):
        """
        Forward pass through UroFusion-X
        
        Args:
            modality_data: Dict containing data for each modality
                - 'ct': CT scan data [batch_size, 1, H, W, D]
                - 'mri': MRI scan data [batch_size, 1, H, W, D]
                - 'wsi': WSI patch data [batch_size, num_patches, 3, 224, 224]
                - 'genomics': Gene expression data [batch_size, num_genes]
                - 'lab': Laboratory data [batch_size, num_features]
            modality_masks: Dict indicating available modalities
            gene_adjacency: Gene adjacency matrix for pathway connections
            
        Returns:
            Dict containing predictions for all tasks
        """
        
        # Extract features from each modality
        modality_features = {}
        
        # Imaging modalities (CT/MRI)
        imaging_features = self._process_imaging_modalities(modality_data, modality_masks)
        if imaging_features is not None:
            modality_features['imaging'] = imaging_features
        
        # WSI modality
        if self._is_modality_available('wsi', modality_data, modality_masks):
            wsi_data = modality_data['wsi']
            wsi_features = self.wsi_encoder(wsi_data)
            modality_features['wsi'] = wsi_features
        
        # Genomics modality
        if self._is_modality_available('genomics', modality_data, modality_masks):
            genomics_data = modality_data['genomics']
            if gene_adjacency is None:
                # Create identity adjacency if not provided
                num_genes = genomics_data.size(1)
                gene_adjacency = torch.eye(num_genes, device=genomics_data.device)
            
            genomics_features = self.genomics_encoder(genomics_data, gene_adjacency)
            modality_features['genomics'] = genomics_features
        
        # Lab modality
        if self._is_modality_available('lab', modality_data, modality_masks):
            lab_data = modality_data['lab']
            lab_features = self.lab_encoder(lab_data)
            modality_features['lab'] = lab_features
        
        # Handle case where no modalities are available
        if not modality_features:
            return self._get_zero_predictions(modality_data)
        
        # Fusion
        fused_features = self.fusion_module(modality_features, modality_masks)
        
        # Multi-task predictions
        predictions = self.multitask_head(fused_features)
        
        # Store intermediate outputs for analysis
        self._store_intermediate_outputs(modality_features, fused_features)
        
        return predictions
    
    def _process_imaging_modalities(self, modality_data, modality_masks):
        """Process CT and MRI imaging modalities"""
        imaging_data = []
        
        # Process CT
        if self._is_modality_available('ct', modality_data, modality_masks):
            imaging_data.append(modality_data['ct'])
        
        # Process MRI
        if self._is_modality_available('mri', modality_data, modality_masks):
            imaging_data.append(modality_data['mri'])
        
        if not imaging_data:
            return None
        
        # Concatenate imaging data
        combined_imaging = torch.cat(imaging_data, dim=0)
        
        # Pass through imaging encoder
        imaging_features = self.imaging_encoder(combined_imaging)
        
        return imaging_features
    
    def _is_modality_available(self, modality_name, modality_data, modality_masks):
        """Check if a modality is available and has data"""
        if modality_name not in modality_data:
            return False
        
        if modality_data[modality_name] is None:
            return False
        
        if modality_masks is not None:
            if modality_name in modality_masks:
                # Check if any sample has this modality
                return torch.sum(modality_masks[modality_name]) > 0
        
        return True
    
    def _get_zero_predictions(self, modality_data):
        """Return zero predictions when no modalities are available"""
        # Infer batch size from any available data
        batch_size = 1
        device = next(self.parameters()).device
        
        for data in modality_data.values():
            if data is not None:
                batch_size = data.size(0)
                device = data.device
                break
        
        return {
            'diagnosis': torch.zeros(batch_size, 3, device=device),
            'grading': torch.zeros(batch_size, 4, device=device),
            'subtyping': torch.zeros(batch_size, 5, device=device),
            'survival': torch.zeros(batch_size, 2, 100, device=device)  # DeepHit format
        }
    
    def _store_intermediate_outputs(self, modality_features, fused_features):
        """Store intermediate outputs for visualization and analysis"""
        self.last_modality_features = modality_features
        self.last_fused_features = fused_features
        
        # Store attention weights if available
        if hasattr(self.fusion_module, 'last_gate_values'):
            self.last_gate_values = self.fusion_module.last_gate_values
        
        if hasattr(self.wsi_encoder, 'last_attention_weights'):
            self.last_wsi_attention = self.wsi_encoder.last_attention_weights
    
    def get_attention_maps(self):
        """Extract attention maps for visualization"""
        attention_maps = {}
        
        # WSI attention weights
        if hasattr(self, 'last_wsi_attention'):
            attention_maps['wsi_attention'] = self.last_wsi_attention
        
        # Fusion gate values
        if hasattr(self, 'last_gate_values'):
            attention_maps['gate_values'] = self.last_gate_values
        
        return attention_maps
    
    def get_modality_features(self):
        """Get extracted modality features"""
        if hasattr(self, 'last_modality_features'):
            return self.last_modality_features
        return {}
    
    def get_fused_features(self):
        """Get fused features"""
        if hasattr(self, 'last_fused_features'):
            return self.last_fused_features
        return None
    
    def count_parameters(self):
        """Count total number of parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def count_parameters_by_module(self):
        """Count parameters for each module"""
        param_counts = {}
        
        param_counts['imaging_encoder'] = sum(
            p.numel() for p in self.imaging_encoder.parameters() if p.requires_grad)
        param_counts['wsi_encoder'] = sum(
            p.numel() for p in self.wsi_encoder.parameters() if p.requires_grad)
        param_counts['genomics_encoder'] = sum(
            p.numel() for p in self.genomics_encoder.parameters() if p.requires_grad)
        param_counts['lab_encoder'] = sum(
            p.numel() for p in self.lab_encoder.parameters() if p.requires_grad)
        param_counts['fusion_module'] = sum(
            p.numel() for p in self.fusion_module.parameters() if p.requires_grad)
        param_counts['multitask_head'] = sum(
            p.numel() for p in self.multitask_head.parameters() if p.requires_grad)
        
        return param_counts
    
    def freeze_encoder(self, encoder_name):
        """Freeze parameters of a specific encoder"""
        if encoder_name == 'imaging':
            for param in self.imaging_encoder.parameters():
                param.requires_grad = False
        elif encoder_name == 'wsi':
            for param in self.wsi_encoder.parameters():
                param.requires_grad = False
        elif encoder_name == 'genomics':
            for param in self.genomics_encoder.parameters():
                param.requires_grad = False
        elif encoder_name == 'lab':
            for param in self.lab_encoder.parameters():
                param.requires_grad = False
        else:
            raise ValueError(f"Unknown encoder: {encoder_name}")
    
    def unfreeze_encoder(self, encoder_name):
        """Unfreeze parameters of a specific encoder"""
        if encoder_name == 'imaging':
            for param in self.imaging_encoder.parameters():
                param.requires_grad = True
        elif encoder_name == 'wsi':
            for param in self.wsi_encoder.parameters():
                param.requires_grad = True
        elif encoder_name == 'genomics':
            for param in self.genomics_encoder.parameters():
                param.requires_grad = True
        elif encoder_name == 'lab':
            for param in self.lab_encoder.parameters():
                param.requires_grad = True
        else:
            raise ValueError(f"Unknown encoder: {encoder_name}")
    
    def get_encoder_outputs(self, modality_data, modality_masks=None, gene_adjacency=None):
        """Get outputs from individual encoders (useful for analysis)"""
        encoder_outputs = {}
        
        # Imaging encoder
        imaging_features = self._process_imaging_modalities(modality_data, modality_masks)
        if imaging_features is not None:
            encoder_outputs['imaging'] = imaging_features
        
        # WSI encoder
        if self._is_modality_available('wsi', modality_data, modality_masks):
            wsi_features = self.wsi_encoder(modality_data['wsi'])
            encoder_outputs['wsi'] = wsi_features
        
        # Genomics encoder
        if self._is_modality_available('genomics', modality_data, modality_masks):
            if gene_adjacency is None:
                num_genes = modality_data['genomics'].size(1)
                gene_adjacency = torch.eye(num_genes, device=modality_data['genomics'].device)
            
            genomics_features = self.genomics_encoder(modality_data['genomics'], gene_adjacency)
            encoder_outputs['genomics'] = genomics_features
        
        # Lab encoder
        if self._is_modality_available('lab', modality_data, modality_masks):
            lab_features = self.lab_encoder(modality_data['lab'])
            encoder_outputs['lab'] = lab_features
        
        return encoder_outputs
    
    def set_dropout_rate(self, dropout_rate):
        """Set dropout rate for all modules"""
        def set_dropout_recursive(module, rate):
            for child in module.children():
                if isinstance(child, nn.Dropout):
                    child.p = rate
                else:
                    set_dropout_recursive(child, rate)
        
        set_dropout_recursive(self, dropout_rate)


# Factory function to create UroFusion-X model
def create_urofusion_x(config):
    """Factory function to create UroFusion-X model"""
    return UroFusionX(config)


# Model summary function
def print_model_summary(model, input_shapes=None):
    """Print detailed model summary"""
    print("=" * 80)
    print("UroFusion-X Model Summary")
    print("=" * 80)
    
    # Parameter counts
    param_counts = model.count_parameters_by_module()
    total_params = model.count_parameters()
    
    print(f"\nParameter Counts:")
    print(f"{'Module':<20} {'Parameters':<15} {'Percentage':<10}")
    print("-" * 50)
    
    for module, count in param_counts.items():
        percentage = (count / total_params) * 100
        print(f"{module:<20} {count:>12,} {percentage:>8.1f}%")
    
    print("-" * 50)
    print(f"{'Total':<20} {total_params:>12,} {100.0:>8.1f}%")
    
    # Model architecture
    print(f"\nModel Architecture:")
    print(f"- Imaging Encoder: 3D Swin-UNETR")
    print(f"- WSI Encoder: Transformer MIL")
    print(f"- Genomics Encoder: Pathway GNN")
    print(f"- Lab Encoder: TabTransformer")
    print(f"- Fusion: Cross-modal Co-attention + Gated PoE")
    print(f"- Heads: Multi-task (Diagnosis, Grading, Subtyping, Survival)")
    
    # Input/Output shapes
    if input_shapes:
        print(f"\nExpected Input Shapes:")
        for modality, shape in input_shapes.items():
            print(f"- {modality}: {shape}")
    
    print(f"\nOutput Tasks:")
    print(f"- Diagnosis: 3 classes (Normal, Benign, Malignant)")
    print(f"- Grading: 4 classes (G1, G2, G3, G4)")
    print(f"- Subtyping: 5 molecular subtypes")
    print(f"- Survival: DeepHit hazards [batch_size, 2, 100]")
    
    print("=" * 80)


# Example usage
if __name__ == "__main__":
    print("UroFusion-X model implementation completed!")
    
    # Create dummy config for testing
    class DummyConfig:
        def __init__(self):
            self.model = self._create_model_config()
        
        def _create_model_config(self):
            config = type('Config', (), {})()
            
            # Imaging encoder config
            config.imaging_encoder = type('Config', (), {})()
            config.imaging_encoder.img_size = [128, 128, 64]
            config.imaging_encoder.in_channels = 1
            config.imaging_encoder.out_channels = 512
            config.imaging_encoder.feature_size = 48
            config.imaging_encoder.use_checkpoint = True
            config.imaging_encoder.spatial_dims = 3
            config.imaging_encoder.pretrained = True
            config.imaging_encoder.mae_pretrain = True
            
            # WSI encoder config
            config.wsi_encoder = type('Config', (), {})()
            config.wsi_encoder.patch_encoder = 'vit_small_patch16_224'
            config.wsi_encoder.patch_dim = 384
            config.wsi_encoder.hidden_dim = 512
            config.wsi_encoder.num_heads = 8
            config.wsi_encoder.num_layers = 4
            config.wsi_encoder.dropout = 0.1
            config.wsi_encoder.attention_pooling = True
            
            # Genomics encoder config
            config.genomics_encoder = type('Config', (), {})()
            config.genomics_encoder.input_dim = 2000
            config.genomics_encoder.hidden_dim = 256
            config.genomics_encoder.num_layers = 3
            config.genomics_encoder.gnn_type = 'gcn'
            config.genomics_encoder.dropout = 0.2
            config.genomics_encoder.pathway_aggregation = 'attention'
            
            # Lab encoder config
            config.lab_encoder = type('Config', (), {})()
            config.lab_encoder.input_dim = 50
            config.lab_encoder.hidden_dim = 128
            config.lab_encoder.num_heads = 4
            config.lab_encoder.num_layers = 3
            config.lab_encoder.dropout = 0.1
            
            # Fusion config
            config.fusion = type('Config', (), {})()
            config.fusion.fusion_dim = 512
            config.fusion.num_heads = 8
            config.fusion.dropout = 0.1
            config.fusion.use_co_attention = True
            config.fusion.gating_mechanism = 'sigmoid'
            
            # Heads config
            config.heads = type('Config', (), {})()
            config.heads.diagnosis = type('Config', (), {})()
            config.heads.diagnosis.num_classes = 3
            config.heads.diagnosis.hidden_dim = 256
            config.heads.diagnosis.dropout = 0.2
            
            config.heads.grading = type('Config', (), {})()
            config.heads.grading.num_classes = 4
            config.heads.grading.hidden_dim = 256
            config.heads.grading.dropout = 0.2
            
            config.heads.subtyping = type('Config', (), {})()
            config.heads.subtyping.num_classes = 5
            config.heads.subtyping.hidden_dim = 256
            config.heads.subtyping.dropout = 0.2
            
            config.heads.survival = type('Config', (), {})()
            config.heads.survival.hidden_dim = 256
            config.heads.survival.dropout = 0.2
            config.heads.survival.use_deephit = True
            config.heads.survival.num_durations = 100
            
            return config
    
    # Test model creation
    config = DummyConfig()
    model = create_urofusion_x(config)
    
    # Print model summary
    input_shapes = {
        'ct': '[batch_size, 1, 128, 128, 64]',
        'mri': '[batch_size, 1, 128, 128, 64]',
        'wsi': '[batch_size, num_patches, 3, 224, 224]',
        'genomics': '[batch_size, 2000]',
        'lab': '[batch_size, 50]'
    }
    
    print_model_summary(model, input_shapes)
    
    print(f"\nModel created successfully!")
    print(f"Ready for two-stage training and evaluation.")
