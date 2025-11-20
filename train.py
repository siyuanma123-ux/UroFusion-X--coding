#!/usr/bin/env python3
"""
Main training script for UroFusion-X
Supports full training, ablation studies, and missing-modality experiments
"""

import os
import sys
import argparse
import torch
import numpy as np
import random
from omegaconf import OmegaConf
import warnings
warnings.filterwarnings("ignore")

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

# Import our modules
from models.urofusion_x import create_urofusion_x, print_model_summary
from data.datasets import MultiCenterDataModule, MissingModalityTestDataset
from training.trainer import UroFusionTrainer
from evaluation.metrics import ComprehensiveEvaluator
from visualization.visualizers import UroFusionDashboard


def set_seed(seed):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='UroFusion-X Training Script')
    
    # Configuration
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--experiment_name', type=str, default=None,
                       help='Experiment name (overrides config)')
    
    # Experiment type
    parser.add_argument('--mode', type=str, default='full',
                       choices=['full', 'ablation', 'missing_modality', 'evaluate'],
                       help='Training mode')
    
    # Ablation study options
    parser.add_argument('--ablation_type', type=str, default='modality',
                       choices=['modality', 'fusion', 'loss', 'architecture'],
                       help='Type of ablation study')
    parser.add_argument('--remove_modalities', type=str, nargs='+', default=[],
                       choices=['ct', 'mri', 'wsi', 'genomics', 'lab'],
                       help='Modalities to remove for ablation')
    
    # Missing modality experiment
    parser.add_argument('--missing_patterns', type=str, nargs='+', default=None,
                       help='Missing modality patterns to test')
    
    # Model and training options
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cpu, cuda)')
    parser.add_argument('--num_workers', type=int, default=None,
                       help='Number of data loading workers')
    
    # Evaluation options
    parser.add_argument('--model_path', type=str, default=None,
                       help='Path to trained model for evaluation')
    parser.add_argument('--save_predictions', action='store_true',
                       help='Save predictions during evaluation')
    parser.add_argument('--create_visualizations', action='store_true',
                       help='Create visualization dashboard')
    
    # Other options
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode (smaller dataset, fewer epochs)')
    parser.add_argument('--no_wandb', action='store_true',
                       help='Disable wandb logging')
    
    return parser.parse_args()


def setup_device(device_arg):
    """Setup computation device"""
    if device_arg == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = device_arg
    
    print(f"Using device: {device}")
    
    if device == 'cuda':
        print(f"CUDA device: {torch.cuda.get_device_name()}")
        print(f"CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    return device


def create_ablation_config(base_config, ablation_type, remove_modalities=None):
    """Create configuration for ablation study"""
    config = OmegaConf.create(base_config)
    
    if ablation_type == 'modality' and remove_modalities:
        # Remove specified modalities
        available_modalities = [m for m in config.data.modalities 
                              if m not in remove_modalities]
        config.data.modalities = available_modalities
        
        print(f"Ablation study: Removing modalities {remove_modalities}")
        print(f"Available modalities: {available_modalities}")
    
    elif ablation_type == 'fusion':
        # Disable cross-modal attention
        config.model.fusion.use_co_attention = False
        print("Ablation study: Disabled cross-modal co-attention")
    
    elif ablation_type == 'loss':
        # Remove auxiliary losses
        config.loss.contrastive_weight = 0.0
        config.loss.consistency_weight = 0.0
        print("Ablation study: Removed auxiliary losses")
    
    elif ablation_type == 'architecture':
        # Simplify architecture
        for encoder in ['wsi_encoder', 'genomics_encoder', 'lab_encoder']:
            if hasattr(config.model, encoder):
                getattr(config.model, encoder).num_layers = 2
        print("Ablation study: Simplified architecture")
    
    return config


def run_full_training(config, device):
    """Run full UroFusion-X training"""
    print("Starting full UroFusion-X training...")
    
    # Create data module
    data_module = MultiCenterDataModule(config)
    
    # Create model
    model = create_urofusion_x(config).to(device)
    
    # Print model summary
    input_shapes = {
        'ct': f'[batch_size, 1, {config.preprocessing.imaging.target_size[0]}, {config.preprocessing.imaging.target_size[1]}, {config.preprocessing.imaging.target_size[2]}]',
        'mri': f'[batch_size, 1, {config.preprocessing.imaging.target_size[0]}, {config.preprocessing.imaging.target_size[1]}, {config.preprocessing.imaging.target_size[2]}]',
        'wsi': f'[batch_size, {config.preprocessing.wsi.max_patches}, 3, 224, 224]',
        'genomics': f'[batch_size, {config.preprocessing.genomics.top_genes}]',
        'lab': '[batch_size, 50]'
    }
    print_model_summary(model, input_shapes)
    
    # Create trainer
    trainer = UroFusionTrainer(config, model, data_module, device)
    
    # Run training
    trainer.train()
    
    # Evaluate on test set
    print("Evaluating on test set...")
    test_metrics = trainer.evaluate()
    
    print("Full training completed!")
    return trainer, test_metrics


def run_ablation_study(config, device, ablation_type, remove_modalities=None):
    """Run ablation study"""
    print(f"Starting ablation study: {ablation_type}")
    
    # Create ablation config
    ablation_config = create_ablation_config(config, ablation_type, remove_modalities)
    
    # Update experiment name
    if ablation_type == 'modality' and remove_modalities:
        ablation_name = f"ablation_{ablation_type}_remove_{'_'.join(remove_modalities)}"
    else:
        ablation_name = f"ablation_{ablation_type}"
    
    ablation_config.experiment.name = f"{config.experiment.name}_{ablation_name}"
    
    # Run training with ablation config
    trainer, test_metrics = run_full_training(ablation_config, device)
    
    print(f"Ablation study {ablation_type} completed!")
    return trainer, test_metrics


def run_missing_modality_experiment(config, device, missing_patterns=None):
    """Run missing modality robustness experiment"""
    print("Starting missing modality robustness experiment...")
    
    # Create data module
    data_module = MultiCenterDataModule(config)
    
    # Create model
    model = create_urofusion_x(config).to(device)
    
    # Load trained model if available
    model_path = os.path.join(config.experiment.save_dir, config.experiment.name, 'final_model.pt')
    if os.path.exists(model_path):
        print(f"Loading trained model from {model_path}")
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        print("Warning: No trained model found. Using randomly initialized model.")
    
    # Create missing modality test dataset
    test_dataset = data_module.test_dataset
    missing_test_dataset = MissingModalityTestDataset(
        test_dataset, missing_patterns=missing_patterns)
    
    # Create test loader
    test_loader = torch.utils.data.DataLoader(
        missing_test_dataset,
        batch_size=config.training.stage2.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        collate_fn=data_module.collate_fn
    )
    
    # Evaluate with different missing patterns
    print("Evaluating missing modality robustness...")
    
    # Initialize evaluator
    task_configs = {
        'diagnosis': {'num_classes': 3, 'class_names': ['Normal', 'Benign', 'Malignant']},
        'grading': {'num_classes': 4, 'class_names': ['G1', 'G2', 'G3', 'G4']},
        'subtyping': {'num_classes': 5, 'class_names': [f'Subtype_{i}' for i in range(5)]}
    }
    evaluator = ComprehensiveEvaluator(task_configs)
    
    # Track results by missing pattern
    pattern_results = {}
    
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            # Move to device
            for key in batch['modality_data']:
                if batch['modality_data'][key] is not None:
                    batch['modality_data'][key] = batch['modality_data'][key].to(device)
            
            for key in batch['modality_masks']:
                batch['modality_masks'][key] = batch['modality_masks'][key].to(device)
            
            for key in batch['targets']:
                batch['targets'][key] = batch['targets'][key].to(device)
            
            batch['gene_adjacency'] = batch['gene_adjacency'].to(device)
            
            # Forward pass
            predictions = model(
                batch['modality_data'], 
                batch['modality_masks'],
                batch['gene_adjacency']
            )
            
            # Group by missing pattern
            for i, metadata in enumerate(batch['metadata']):
                pattern_idx = metadata['pattern_idx']
                missing_pattern = metadata['missing_pattern']
                
                if pattern_idx not in pattern_results:
                    pattern_results[pattern_idx] = {
                        'pattern': missing_pattern,
                        'predictions': [],
                        'targets': []
                    }
                
                # Extract predictions and targets for this sample
                sample_preds = {k: v[i:i+1] for k, v in predictions.items()}
                sample_targets = {k: v[i:i+1] for k, v in batch['targets'].items()}
                
                pattern_results[pattern_idx]['predictions'].append(sample_preds)
                pattern_results[pattern_idx]['targets'].append(sample_targets)
    
    # Compute metrics for each pattern
    final_results = {}
    for pattern_idx, pattern_data in pattern_results.items():
        print(f"\nEvaluating pattern {pattern_idx}: Missing {pattern_data['pattern']}")
        
        # Combine predictions and targets
        combined_preds = {}
        combined_targets = {}
        
        for key in pattern_data['predictions'][0].keys():
            combined_preds[key] = torch.cat([p[key] for p in pattern_data['predictions']])
        
        for key in pattern_data['targets'][0].keys():
            combined_targets[key] = torch.cat([t[key] for t in pattern_data['targets']])
        
        # Evaluate
        evaluator.reset_all()
        
        # Update evaluator with combined data
        for task in ['diagnosis', 'grading', 'subtyping']:
            if task in combined_preds:
                pred_dict = {
                    task: torch.argmax(combined_preds[task], dim=1),
                    f'{task}_probs': torch.softmax(combined_preds[task], dim=1)
                }
                target_dict = {task: combined_targets[task].squeeze()}
                evaluator.update(pred_dict, target_dict, task)
        
        if 'survival' in combined_preds:
            pred_dict = {'risk_scores': torch.sum(combined_preds['survival'], dim=(1, 2))}
            target_dict = {
                'durations': combined_targets['duration'].squeeze(),
                'events': combined_targets['event'].squeeze()
            }
            evaluator.update(pred_dict, target_dict, 'survival')
        
        # Compute metrics
        pattern_metrics = evaluator.compute_all(include_bootstrap=False)
        final_results[pattern_idx] = {
            'pattern': pattern_data['pattern'],
            'metrics': pattern_metrics
        }
        
        # Print key metrics
        if 'diagnosis' in pattern_metrics:
            print(f"  Diagnosis AUROC: {pattern_metrics['diagnosis'].get('auroc_macro', 0):.3f}")
        if 'survival' in pattern_metrics:
            print(f"  Survival C-index: {pattern_metrics['survival'].get('c_index', 0):.3f}")
    
    print("Missing modality experiment completed!")
    return final_results


def run_evaluation(config, device, model_path, save_predictions=False, create_visualizations=False):
    """Run evaluation on trained model"""
    print(f"Evaluating model from {model_path}")
    
    # Create data module
    data_module = MultiCenterDataModule(config)
    
    # Create model
    model = create_urofusion_x(config).to(device)
    
    # Load trained model
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Create trainer for evaluation
    trainer = UroFusionTrainer(config, model, data_module, device)
    
    # Evaluate
    test_metrics = trainer.evaluate()
    
    print("Evaluation Results:")
    for task, metrics in test_metrics.items():
        if isinstance(metrics, dict):
            print(f"\n{task.upper()}:")
            for metric, value in metrics.items():
                if isinstance(value, (int, float)):
                    print(f"  {metric}: {value:.4f}")
    
    # Create visualizations if requested
    if create_visualizations:
        print("Creating visualization dashboard...")
        dashboard = UroFusionDashboard()
        
        # Collect model outputs for visualization
        model_outputs = {
            'attention_maps': model.get_attention_maps(),
            'features': {
                'embeddings': model.get_fused_features(),
                'labels': None  # Would be extracted from test data
            }
        }
        
        # Create visualization report
        figures = dashboard.create_comprehensive_report(
            model_outputs, save_dir=f"visualizations/{config.experiment.name}/")
        
        print(f"Visualizations saved to visualizations/{config.experiment.name}/")
    
    return test_metrics


def main():
    """Main function"""
    # Parse arguments
    args = parse_arguments()
    
    # Load configuration
    config = OmegaConf.load(args.config)
    
    # Override config with command line arguments
    if args.experiment_name:
        config.experiment.name = args.experiment_name
    
    if args.num_workers:
        config.data.num_workers = args.num_workers
    
    if args.no_wandb:
        config.experiment.use_wandb = False
    
    # Debug mode
    if args.debug:
        print("Debug mode enabled")
        config.training.stage1.epochs = 2
        config.training.stage2.epochs = 2
        config.data.num_workers = 0
        config.experiment.use_wandb = False
    
    # Set seed
    set_seed(config.experiment.seed)
    
    # Setup device
    device = setup_device(args.device)
    
    # Print configuration
    print("Configuration:")
    print(OmegaConf.to_yaml(config))
    
    # Run experiment based on mode
    if args.mode == 'full':
        trainer, test_metrics = run_full_training(config, device)
        
    elif args.mode == 'ablation':
        trainer, test_metrics = run_ablation_study(
            config, device, args.ablation_type, args.remove_modalities)
        
    elif args.mode == 'missing_modality':
        test_metrics = run_missing_modality_experiment(
            config, device, args.missing_patterns)
        
    elif args.mode == 'evaluate':
        if not args.model_path:
            raise ValueError("Model path required for evaluation mode")
        
        test_metrics = run_evaluation(
            config, device, args.model_path, 
            args.save_predictions, args.create_visualizations)
    
    print("\nExperiment completed successfully!")


if __name__ == '__main__':
    main()
