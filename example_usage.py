#!/usr/bin/env python3
"""
Example usage script for UroFusion-X
Demonstrates basic model usage and evaluation
"""

import os
import sys
import torch
import numpy as np
from omegaconf import OmegaConf

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from models.urofusion_x import create_urofusion_x, print_model_summary
from data.datasets import MultiCenterDataModule
from evaluation.metrics import ComprehensiveEvaluator
from visualization.visualizers import UroFusionDashboard


def create_dummy_config():
    """Create a minimal configuration for demonstration"""
    config_dict = {
        'data': {
            'root_dir': 'data/',
            'centers': ['center_A', 'center_B'],
            'modalities': ['ct', 'wsi', 'genomics', 'lab'],
            'num_workers': 2,
            'pin_memory': False
        },
        'preprocessing': {
            'imaging': {'target_size': [64, 64, 32]},
            'wsi': {'max_patches': 100},
            'genomics': {'top_genes': 1000}
        },
        'model': {
            'imaging_encoder': {
                'img_size': [64, 64, 32],
                'in_channels': 1,
                'out_channels': 256,
                'feature_size': 24,
                'use_checkpoint': False,
                'spatial_dims': 3,
                'pretrained': False,
                'mae_pretrain': False
            },
            'wsi_encoder': {
                'patch_encoder': 'vit_small_patch16_224',
                'patch_dim': 384,
                'hidden_dim': 256,
                'num_heads': 4,
                'num_layers': 2,
                'dropout': 0.1,
                'attention_pooling': True
            },
            'genomics_encoder': {
                'input_dim': 1000,
                'hidden_dim': 128,
                'num_layers': 2,
                'gnn_type': 'gcn',
                'dropout': 0.2,
                'pathway_aggregation': 'attention'
            },
            'lab_encoder': {
                'input_dim': 50,
                'hidden_dim': 64,
                'num_heads': 4,
                'num_layers': 2,
                'dropout': 0.1
            },
            'fusion': {
                'fusion_dim': 256,
                'num_heads': 4,
                'dropout': 0.1,
                'use_co_attention': True,
                'gating_mechanism': 'sigmoid'
            },
            'heads': {
                'diagnosis': {'num_classes': 3, 'hidden_dim': 128, 'dropout': 0.2},
                'grading': {'num_classes': 4, 'hidden_dim': 128, 'dropout': 0.2},
                'subtyping': {'num_classes': 5, 'hidden_dim': 128, 'dropout': 0.2},
                'survival': {'hidden_dim': 128, 'dropout': 0.2, 'use_deephit': True, 'num_durations': 50}
            }
        },
        'training': {
            'stage1': {'epochs': 2, 'batch_size': 4, 'lr': 1e-4},
            'stage2': {'epochs': 2, 'batch_size': 4, 'lr': 5e-5, 'modality_dropout': 0.3, 'curriculum_dropout': True}
        },
        'experiment': {
            'name': 'demo_experiment',
            'save_dir': 'experiments/',
            'use_wandb': False,
            'seed': 42
        }
    }
    
    return OmegaConf.create(config_dict)


def demonstrate_model_creation():
    """Demonstrate model creation and summary"""
    print("=" * 60)
    print("UroFusion-X Model Creation Demo")
    print("=" * 60)
    
    # Create configuration
    config = create_dummy_config()
    
    # Create model
    print("Creating UroFusion-X model...")
    model = create_urofusion_x(config)
    
    # Print model summary
    input_shapes = {
        'ct': '[batch_size, 1, 64, 64, 32]',
        'wsi': '[batch_size, 100, 3, 224, 224]',
        'genomics': '[batch_size, 1000]',
        'lab': '[batch_size, 50]'
    }
    
    print_model_summary(model, input_shapes)
    
    return model, config


def demonstrate_forward_pass():
    """Demonstrate forward pass with dummy data"""
    print("\n" + "=" * 60)
    print("Forward Pass Demo")
    print("=" * 60)
    
    model, config = demonstrate_model_creation()
    model.eval()
    
    # Create dummy input data
    batch_size = 2
    
    modality_data = {
        'ct': torch.randn(batch_size, 1, 64, 64, 32),
        'wsi': torch.randn(batch_size, 100, 3, 224, 224),
        'genomics': torch.randn(batch_size, 1000),
        'lab': torch.randn(batch_size, 50)
    }
    
    modality_masks = {
        'ct': torch.ones(batch_size),
        'wsi': torch.ones(batch_size),
        'genomics': torch.ones(batch_size),
        'lab': torch.ones(batch_size)
    }
    
    # Create gene adjacency matrix
    gene_adjacency = torch.eye(1000) + 0.1 * torch.randn(1000, 1000)
    gene_adjacency = (gene_adjacency + gene_adjacency.t()) / 2  # Make symmetric
    gene_adjacency = torch.clamp(gene_adjacency, 0, 1)
    
    print("Input shapes:")
    for modality, data in modality_data.items():
        print(f"  {modality}: {data.shape}")
    
    # Forward pass
    print("\nRunning forward pass...")
    with torch.no_grad():
        predictions = model(modality_data, modality_masks, gene_adjacency)
    
    print("\nOutput shapes:")
    for task, output in predictions.items():
        print(f"  {task}: {output.shape}")
    
    # Get attention maps
    attention_maps = model.get_attention_maps()
    print(f"\nAttention maps available: {list(attention_maps.keys())}")
    
    return model, predictions, modality_data


def demonstrate_missing_modality():
    """Demonstrate handling of missing modalities"""
    print("\n" + "=" * 60)
    print("Missing Modality Demo")
    print("=" * 60)
    
    model, config = demonstrate_model_creation()
    model.eval()
    
    batch_size = 2
    
    # Create data with missing modalities
    modality_data = {
        'ct': torch.randn(batch_size, 1, 64, 64, 32),
        'wsi': None,  # Missing WSI
        'genomics': torch.randn(batch_size, 1000),
        'lab': None   # Missing lab data
    }
    
    modality_masks = {
        'ct': torch.ones(batch_size),
        'wsi': torch.zeros(batch_size),  # Indicate missing
        'genomics': torch.ones(batch_size),
        'lab': torch.zeros(batch_size)   # Indicate missing
    }
    
    gene_adjacency = torch.eye(1000)
    
    print("Available modalities: ct, genomics")
    print("Missing modalities: wsi, lab")
    
    # Forward pass with missing modalities
    with torch.no_grad():
        predictions = model(modality_data, modality_masks, gene_adjacency)
    
    print("\nModel successfully handled missing modalities!")
    print("Output shapes:")
    for task, output in predictions.items():
        print(f"  {task}: {output.shape}")


def demonstrate_evaluation():
    """Demonstrate evaluation metrics"""
    print("\n" + "=" * 60)
    print("Evaluation Demo")
    print("=" * 60)
    
    # Create dummy predictions and targets
    batch_size = 100
    
    # Classification predictions
    diagnosis_logits = torch.randn(batch_size, 3)
    diagnosis_probs = torch.softmax(diagnosis_logits, dim=1)
    diagnosis_preds = torch.argmax(diagnosis_probs, dim=1)
    diagnosis_targets = torch.randint(0, 3, (batch_size,))
    
    # Survival predictions
    risk_scores = torch.randn(batch_size)
    durations = torch.exponential(torch.ones(batch_size) * 50)
    events = torch.bernoulli(torch.ones(batch_size) * 0.7)
    
    # Initialize evaluator
    task_configs = {
        'diagnosis': {'num_classes': 3, 'class_names': ['Normal', 'Benign', 'Malignant']}
    }
    evaluator = ComprehensiveEvaluator(task_configs)
    
    # Update evaluator
    pred_dict = {
        'diagnosis': diagnosis_preds,
        'diagnosis_probs': diagnosis_probs,
        'risk_scores': risk_scores
    }
    
    target_dict = {
        'diagnosis': diagnosis_targets,
        'durations': durations,
        'events': events
    }
    
    evaluator.update(pred_dict, target_dict, 'diagnosis')
    evaluator.update(pred_dict, target_dict, 'survival')
    
    # Compute metrics
    results = evaluator.compute_all(include_bootstrap=False)
    
    print("Evaluation Results:")
    for task, metrics in results.items():
        if isinstance(metrics, dict):
            print(f"\n{task.upper()}:")
            for metric, value in metrics.items():
                if isinstance(value, (int, float)):
                    print(f"  {metric}: {value:.4f}")


def demonstrate_data_loading():
    """Demonstrate data loading with dummy dataset"""
    print("\n" + "=" * 60)
    print("Data Loading Demo")
    print("=" * 60)
    
    config = create_dummy_config()
    
    # Create data module
    print("Creating data module with dummy multi-center data...")
    data_module = MultiCenterDataModule(config)
    
    # Get data loaders
    train_loader = data_module.train_dataloader()
    val_loader = data_module.val_dataloader()
    test_loader = data_module.test_dataloader()
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Sample a batch
    print("\nSampling a training batch...")
    batch = next(iter(train_loader))
    
    print("Batch structure:")
    print(f"  Modality data keys: {list(batch['modality_data'].keys())}")
    print(f"  Target keys: {list(batch['targets'].keys())}")
    print(f"  Batch size: {len(batch['metadata'])}")
    
    # Check modality availability
    print("\nModality availability in batch:")
    for modality in config.data.modalities:
        if modality in batch['modality_data']:
            available = torch.sum(batch['modality_masks'][modality]).item()
            total = len(batch['modality_masks'][modality])
            print(f"  {modality}: {available}/{total} samples")


def demonstrate_visualization():
    """Demonstrate visualization capabilities"""
    print("\n" + "=" * 60)
    print("Visualization Demo")
    print("=" * 60)
    
    # Create dummy data for visualization
    model, predictions, modality_data = demonstrate_forward_pass()
    
    # Initialize dashboard
    dashboard = UroFusionDashboard()
    
    print("Visualization capabilities:")
    print("- Attention maps (imaging, WSI, cross-modal)")
    print("- Genomic pathway networks")
    print("- Survival analysis plots")
    print("- Decision curve analysis")
    print("- Feature embedding visualizations")
    print("- Model interpretability plots")
    
    # Create dummy model outputs for visualization
    model_outputs = {
        'attention_maps': {
            'imaging_attention': torch.randn(64, 64, 32),
            'wsi_attention': torch.randn(100)
        },
        'genomic_data': {
            'adjacency_matrix': torch.eye(100) + 0.1 * torch.randn(100, 100),
            'gene_importance': torch.exponential(torch.ones(100))
        },
        'survival_data': {
            'durations': torch.exponential(torch.ones(200) * 50),
            'events': torch.bernoulli(torch.ones(200) * 0.7),
            'risk_groups': torch.randint(0, 3, (200,))
        },
        'features': {
            'embeddings': torch.randn(200, 256),
            'labels': torch.randint(0, 3, (200,))
        }
    }
    
    print("\nVisualization dashboard ready!")
    print("Use dashboard.create_comprehensive_report(model_outputs) to generate visualizations")


def main():
    """Main demonstration function"""
    print("UroFusion-X Usage Demonstration")
    print("=" * 80)
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Run demonstrations
    try:
        demonstrate_model_creation()
        demonstrate_forward_pass()
        demonstrate_missing_modality()
        demonstrate_evaluation()
        demonstrate_data_loading()
        demonstrate_visualization()
        
        print("\n" + "=" * 80)
        print("All demonstrations completed successfully!")
        print("=" * 80)
        
        print("\nNext steps:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Run full training: python train.py --mode full --debug")
        print("3. Evaluate model: python train.py --mode evaluate --model_path <path>")
        print("4. Create visualizations: python train.py --mode evaluate --create_visualizations")
        print("5. Run ablation studies: python train.py --mode ablation --ablation_type modality")
        
    except Exception as e:
        print(f"\nError during demonstration: {e}")
        print("This is expected if dependencies are not installed.")
        print("Please run: pip install -r requirements.txt")


if __name__ == '__main__':
    main()
