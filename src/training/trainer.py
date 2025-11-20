"""
Training module for UroFusion-X
Implements two-stage training with modality-specific pretraining and joint training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam, AdamW, SGD
from torch.optim.lr_scheduler import (
    CosineAnnealingLR, CosineAnnealingWarmRestarts, 
    ReduceLROnPlateau, OneCycleLR
)
import numpy as np
import os
import json
import wandb
from tqdm import tqdm
from collections import defaultdict
import time
from typing import Dict, List, Optional, Tuple, Any

# Import our modules
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.encoders import SwinUNETR3D, TransformerMIL, PathwayGNN, TabTransformer
from models.fusion import UroFusionModule, ModalityDropout
from models.heads import MultiTaskHead
from models.losses import MultiTaskLoss, RegularizationLoss
from evaluation.metrics import ComprehensiveEvaluator


class UroFusionTrainer:
    """Main trainer for UroFusion-X with two-stage training"""
    
    def __init__(self, config, model, data_module, device='cuda'):
        self.config = config
        self.model = model
        self.data_module = data_module
        self.device = device
        
        # Training configuration
        self.stage1_config = config.training.stage1
        self.stage2_config = config.training.stage2
        self.loss_config = config.loss
        
        # Initialize loss functions
        self.loss_fn = MultiTaskLoss(
            task_weights={
                'diagnosis': self.loss_config.diagnosis_weight,
                'grading': self.loss_config.grading_weight,
                'subtyping': self.loss_config.subtyping_weight,
                'survival': self.loss_config.survival_weight,
                'contrastive': self.loss_config.contrastive_weight,
                'consistency': self.loss_config.consistency_weight
            },
            use_uncertainty_weighting=True
        )
        
        self.regularization_loss = RegularizationLoss(
            weight_decay=self.loss_config.l2_weight
        )
        
        # Initialize evaluator
        task_configs = {
            'diagnosis': {'num_classes': 3, 'class_names': ['Normal', 'Benign', 'Malignant']},
            'grading': {'num_classes': 4, 'class_names': ['G1', 'G2', 'G3', 'G4']},
            'subtyping': {'num_classes': 5, 'class_names': [f'Subtype_{i}' for i in range(5)]}
        }
        self.evaluator = ComprehensiveEvaluator(task_configs)
        
        # Modality dropout for robust training
        self.modality_dropout = ModalityDropout(
            modality_names=['imaging', 'wsi', 'genomics', 'lab'],
            dropout_prob=self.stage2_config.modality_dropout,
            curriculum_dropout=self.stage2_config.curriculum_dropout
        )
        
        # Training state
        self.current_epoch = 0
        self.current_stage = 1
        self.best_val_loss = float('inf')
        self.best_metrics = {}
        self.training_history = defaultdict(list)
        
        # Create save directory
        self.save_dir = os.path.join(
            config.experiment.save_dir, 
            config.experiment.name,
            time.strftime("%Y%m%d_%H%M%S")
        )
        os.makedirs(self.save_dir, exist_ok=True)
        
        # Initialize wandb if requested
        if config.experiment.use_wandb:
            wandb.init(
                project="urofusion-x",
                name=config.experiment.name,
                config=dict(config)
            )
    
    def create_optimizer(self, stage=1):
        """Create optimizer for specific training stage"""
        if stage == 1:
            # Stage 1: Modality-specific pretraining
            lr = self.stage1_config.lr
            weight_decay = self.stage1_config.weight_decay
            epochs = self.stage1_config.epochs
        else:
            # Stage 2: Joint training
            lr = self.stage2_config.lr
            weight_decay = self.stage2_config.weight_decay
            epochs = self.stage2_config.epochs
        
        # Use AdamW optimizer
        optimizer = AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        return optimizer
    
    def create_scheduler(self, optimizer, stage=1):
        """Create learning rate scheduler"""
        if stage == 1:
            scheduler_type = self.stage1_config.scheduler
            epochs = self.stage1_config.epochs
            warmup_epochs = self.stage1_config.warmup_epochs
        else:
            scheduler_type = self.stage2_config.scheduler
            epochs = self.stage2_config.epochs
            warmup_epochs = self.stage2_config.warmup_epochs
        
        if scheduler_type == 'cosine':
            scheduler = CosineAnnealingLR(optimizer, T_max=epochs)
        elif scheduler_type == 'cosine_warm':
            scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=epochs//4)
        elif scheduler_type == 'reduce_plateau':
            scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=10, factor=0.5)
        elif scheduler_type == 'onecycle':
            scheduler = OneCycleLR(
                optimizer, 
                max_lr=optimizer.param_groups[0]['lr'],
                epochs=epochs,
                steps_per_epoch=len(self.data_module.train_dataloader())
            )
        else:
            scheduler = None
        
        return scheduler
    
    def stage1_pretrain_modalities(self):
        """Stage 1: Modality-specific pretraining"""
        print("Starting Stage 1: Modality-specific pretraining...")
        
        # Create optimizer and scheduler
        optimizer = self.create_optimizer(stage=1)
        scheduler = self.create_scheduler(optimizer, stage=1)
        
        # Training loop
        for epoch in range(self.stage1_config.epochs):
            self.current_epoch = epoch
            
            # Training
            train_metrics = self._train_epoch_stage1(optimizer, scheduler)
            
            # Validation
            val_metrics = self._validate_epoch_stage1()
            
            # Log metrics
            self._log_metrics(train_metrics, val_metrics, stage=1, epoch=epoch)
            
            # Save checkpoint
            if epoch % self.config.experiment.save_every == 0:
                self._save_checkpoint(epoch, stage=1)
            
            # Early stopping check
            if self._early_stopping_check(val_metrics['total_loss']):
                print(f"Early stopping at epoch {epoch}")
                break
        
        print("Stage 1 pretraining completed!")
    
    def stage2_joint_training(self):
        """Stage 2: Joint multi-modal training"""
        print("Starting Stage 2: Joint multi-modal training...")
        
        self.current_stage = 2
        
        # Create optimizer and scheduler
        optimizer = self.create_optimizer(stage=2)
        scheduler = self.create_scheduler(optimizer, stage=2)
        
        # Training loop
        for epoch in range(self.stage2_config.epochs):
            self.current_epoch = epoch
            
            # Training
            train_metrics = self._train_epoch_stage2(optimizer, scheduler)
            
            # Validation
            val_metrics = self._validate_epoch_stage2()
            
            # Log metrics
            self._log_metrics(train_metrics, val_metrics, stage=2, epoch=epoch)
            
            # Save checkpoint
            if epoch % self.config.experiment.save_every == 0:
                self._save_checkpoint(epoch, stage=2)
            
            # Early stopping check
            if self._early_stopping_check(val_metrics['total_loss']):
                print(f"Early stopping at epoch {epoch}")
                break
        
        print("Stage 2 joint training completed!")
    
    def _train_epoch_stage1(self, optimizer, scheduler):
        """Training epoch for stage 1 (modality-specific pretraining)"""
        self.model.train()
        epoch_metrics = defaultdict(list)
        
        train_loader = self.data_module.train_dataloader()
        pbar = tqdm(train_loader, desc=f"Stage 1 Epoch {self.current_epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            batch = self._move_batch_to_device(batch)
            
            # Forward pass (individual modality training)
            optimizer.zero_grad()
            
            total_loss = 0.0
            batch_losses = {}
            
            # Train each modality encoder separately
            modality_data = batch['modality_data']
            modality_masks = batch['modality_masks']
            
            # Extract features from each available modality
            modality_features = {}
            
            # Imaging (CT/MRI) - combine if both available
            imaging_features = []
            if 'ct' in modality_data and modality_data['ct'] is not None:
                if torch.sum(modality_masks['ct']) > 0:  # Check if any samples have CT
                    ct_mask = modality_masks['ct'].bool()
                    ct_data = modality_data['ct'][ct_mask]
                    if len(ct_data) > 0:
                        ct_features = self.model.imaging_encoder(ct_data)
                        imaging_features.append(ct_features)
            
            if 'mri' in modality_data and modality_data['mri'] is not None:
                if torch.sum(modality_masks['mri']) > 0:
                    mri_mask = modality_masks['mri'].bool()
                    mri_data = modality_data['mri'][mri_mask]
                    if len(mri_data) > 0:
                        mri_features = self.model.imaging_encoder(mri_data)
                        imaging_features.append(mri_features)
            
            if imaging_features:
                modality_features['imaging'] = torch.cat(imaging_features, dim=0)
            
            # WSI
            if 'wsi' in modality_data and modality_data['wsi'] is not None:
                if torch.sum(modality_masks['wsi']) > 0:
                    wsi_mask = modality_masks['wsi'].bool()
                    wsi_data = modality_data['wsi'][wsi_mask]
                    if len(wsi_data) > 0:
                        wsi_features = self.model.wsi_encoder(wsi_data)
                        modality_features['wsi'] = wsi_features
            
            # Genomics
            if 'genomics' in modality_data and modality_data['genomics'] is not None:
                if torch.sum(modality_masks['genomics']) > 0:
                    genomics_mask = modality_masks['genomics'].bool()
                    genomics_data = modality_data['genomics'][genomics_mask]
                    if len(genomics_data) > 0:
                        gene_adjacency = batch['gene_adjacency']
                        genomics_features = self.model.genomics_encoder(
                            genomics_data.unsqueeze(-1), gene_adjacency)
                        modality_features['genomics'] = genomics_features
            
            # Lab
            if 'lab' in modality_data and modality_data['lab'] is not None:
                if torch.sum(modality_masks['lab']) > 0:
                    lab_mask = modality_masks['lab'].bool()
                    lab_data = modality_data['lab'][lab_mask]
                    if len(lab_data) > 0:
                        lab_features = self.model.lab_encoder(lab_data)
                        modality_features['lab'] = lab_features
            
            # Compute pretraining losses (e.g., reconstruction, contrastive)
            if modality_features:
                # Simple reconstruction loss for pretraining
                for modality, features in modality_features.items():
                    # L2 loss to encourage meaningful representations
                    recon_loss = torch.mean(features ** 2)
                    total_loss += recon_loss
                    batch_losses[f'{modality}_recon'] = recon_loss.item()
            
            # Add regularization
            reg_loss = self.regularization_loss(self.model)
            total_loss += reg_loss
            batch_losses['regularization'] = reg_loss.item()
            
            # Backward pass
            total_loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # Update metrics
            batch_losses['total'] = total_loss.item()
            for key, value in batch_losses.items():
                epoch_metrics[key].append(value)
            
            # Update progress bar
            pbar.set_postfix({'loss': total_loss.item()})
        
        # Update scheduler
        if scheduler and not isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step()
        
        # Compute epoch averages
        epoch_averages = {key: np.mean(values) for key, values in epoch_metrics.items()}
        
        return epoch_averages
    
    def _train_epoch_stage2(self, optimizer, scheduler):
        """Training epoch for stage 2 (joint training)"""
        self.model.train()
        self.modality_dropout.train()
        epoch_metrics = defaultdict(list)
        
        train_loader = self.data_module.train_dataloader()
        pbar = tqdm(train_loader, desc=f"Stage 2 Epoch {self.current_epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            batch = self._move_batch_to_device(batch)
            
            optimizer.zero_grad()
            
            # Apply modality dropout
            modality_data, modality_masks = self.modality_dropout(
                batch['modality_data'], batch['modality_masks']
            )
            
            # Forward pass
            predictions, additional_data = self._forward_pass(
                modality_data, modality_masks, batch['gene_adjacency'])
            
            # Compute losses
            total_loss, individual_losses = self.loss_fn(
                predictions, batch['targets'], additional_data)
            
            # Add regularization
            reg_loss = self.regularization_loss(self.model)
            total_loss += reg_loss
            
            # Backward pass
            total_loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # Update metrics
            batch_losses = {'total': total_loss.item(), 'regularization': reg_loss.item()}
            batch_losses.update({k: v.item() for k, v in individual_losses.items()})
            
            for key, value in batch_losses.items():
                epoch_metrics[key].append(value)
            
            # Update progress bar
            pbar.set_postfix({'loss': total_loss.item()})
        
        # Update scheduler
        if scheduler and not isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step()
        
        # Compute epoch averages
        epoch_averages = {key: np.mean(values) for key, values in epoch_metrics.items()}
        
        return epoch_averages
    
    def _validate_epoch_stage1(self):
        """Validation epoch for stage 1"""
        self.model.eval()
        epoch_metrics = defaultdict(list)
        
        val_loader = self.data_module.val_dataloader()
        
        with torch.no_grad():
            for batch in val_loader:
                batch = self._move_batch_to_device(batch)
                
                # Simple validation loss (feature consistency)
                total_loss = 0.0
                
                # Extract features
                modality_data = batch['modality_data']
                modality_masks = batch['modality_masks']
                
                # Validation loss computation (simplified)
                for modality in ['ct', 'mri', 'wsi', 'genomics', 'lab']:
                    if (modality in modality_data and 
                        modality_data[modality] is not None and
                        torch.sum(modality_masks[modality]) > 0):
                        
                        mask = modality_masks[modality].bool()
                        data = modality_data[modality][mask]
                        
                        if len(data) > 0:
                            if modality in ['ct', 'mri']:
                                features = self.model.imaging_encoder(data)
                            elif modality == 'wsi':
                                features = self.model.wsi_encoder(data)
                            elif modality == 'genomics':
                                features = self.model.genomics_encoder(
                                    data.unsqueeze(-1), batch['gene_adjacency'])
                            elif modality == 'lab':
                                features = self.model.lab_encoder(data)
                            
                            val_loss = torch.mean(features ** 2)
                            total_loss += val_loss
                
                epoch_metrics['total_loss'].append(total_loss.item())
        
        # Compute averages
        epoch_averages = {key: np.mean(values) for key, values in epoch_metrics.items()}
        
        return epoch_averages
    
    def _validate_epoch_stage2(self):
        """Validation epoch for stage 2"""
        self.model.eval()
        self.evaluator.reset_all()
        epoch_metrics = defaultdict(list)
        
        val_loader = self.data_module.val_dataloader()
        
        with torch.no_grad():
            for batch in val_loader:
                batch = self._move_batch_to_device(batch)
                
                # Forward pass
                predictions, additional_data = self._forward_pass(
                    batch['modality_data'], batch['modality_masks'], 
                    batch['gene_adjacency'])
                
                # Compute losses
                total_loss, individual_losses = self.loss_fn(
                    predictions, batch['targets'], additional_data)
                
                # Update metrics
                batch_losses = {'total_loss': total_loss.item()}
                batch_losses.update({k: v.item() for k, v in individual_losses.items()})
                
                for key, value in batch_losses.items():
                    epoch_metrics[key].append(value)
                
                # Update evaluator
                self._update_evaluator(predictions, batch['targets'])
        
        # Compute evaluation metrics
        eval_metrics = self.evaluator.compute_all(include_bootstrap=False)
        
        # Combine with loss metrics
        epoch_averages = {key: np.mean(values) for key, values in epoch_metrics.items()}
        epoch_averages.update({'eval_' + k: v for k, v in eval_metrics.items() 
                              if not isinstance(v, dict)})
        
        return epoch_averages
    
    def _forward_pass(self, modality_data, modality_masks, gene_adjacency):
        """Complete forward pass through the model"""
        # Extract features from each modality
        modality_features = {}
        
        # Imaging
        if self._has_modality(modality_data, modality_masks, ['ct', 'mri']):
            imaging_data = self._get_imaging_data(modality_data, modality_masks)
            if imaging_data is not None:
                modality_features['imaging'] = self.model.imaging_encoder(imaging_data)
        
        # WSI
        if self._has_modality(modality_data, modality_masks, ['wsi']):
            wsi_data = self._get_modality_data(modality_data, modality_masks, 'wsi')
            if wsi_data is not None:
                modality_features['wsi'] = self.model.wsi_encoder(wsi_data)
        
        # Genomics
        if self._has_modality(modality_data, modality_masks, ['genomics']):
            genomics_data = self._get_modality_data(modality_data, modality_masks, 'genomics')
            if genomics_data is not None:
                modality_features['genomics'] = self.model.genomics_encoder(
                    genomics_data.unsqueeze(-1), gene_adjacency)
        
        # Lab
        if self._has_modality(modality_data, modality_masks, ['lab']):
            lab_data = self._get_modality_data(modality_data, modality_masks, 'lab')
            if lab_data is not None:
                modality_features['lab'] = self.model.lab_encoder(lab_data)
        
        # Fusion
        if modality_features:
            fused_features = self.model.fusion_module(modality_features, modality_masks)
            
            # Multi-task heads
            predictions = self.model.multitask_head(fused_features)
            
            # Additional data for losses
            additional_data = {
                'contrastive_features': self._get_contrastive_features(modality_features),
                'attention_maps': self._get_attention_maps(),
                'roi_mask': None  # Would be provided in real data
            }
            
            return predictions, additional_data
        else:
            # No modalities available - return zero predictions
            batch_size = list(modality_masks.values())[0].size(0)
            device = list(modality_masks.values())[0].device
            
            predictions = {
                'diagnosis': torch.zeros(batch_size, 3, device=device),
                'grading': torch.zeros(batch_size, 4, device=device),
                'subtyping': torch.zeros(batch_size, 5, device=device),
                'survival': torch.zeros(batch_size, 2, 100, device=device)
            }
            
            additional_data = {
                'contrastive_features': (torch.zeros(batch_size, 256, device=device),
                                       torch.zeros(batch_size, 256, device=device)),
                'attention_maps': (torch.zeros(batch_size, 128, 128, 64, device=device),
                                 torch.zeros(batch_size, 1000, device=device)),
                'roi_mask': None
            }
            
            return predictions, additional_data
    
    def _has_modality(self, modality_data, modality_masks, modality_names):
        """Check if any of the specified modalities are available"""
        for modality in modality_names:
            if (modality in modality_data and 
                modality_data[modality] is not None and
                torch.sum(modality_masks[modality]) > 0):
                return True
        return False
    
    def _get_modality_data(self, modality_data, modality_masks, modality):
        """Get data for a specific modality"""
        if (modality in modality_data and 
            modality_data[modality] is not None and
            torch.sum(modality_masks[modality]) > 0):
            
            mask = modality_masks[modality].bool()
            data = modality_data[modality][mask]
            return data if len(data) > 0 else None
        return None
    
    def _get_imaging_data(self, modality_data, modality_masks):
        """Combine CT and MRI data for imaging encoder"""
        imaging_data = []
        
        for modality in ['ct', 'mri']:
            data = self._get_modality_data(modality_data, modality_masks, modality)
            if data is not None:
                imaging_data.append(data)
        
        if imaging_data:
            return torch.cat(imaging_data, dim=0)
        return None
    
    def _get_contrastive_features(self, modality_features):
        """Get features for contrastive learning"""
        # Return first two available modality features
        features = list(modality_features.values())
        if len(features) >= 2:
            return (features[0], features[1])
        elif len(features) == 1:
            return (features[0], features[0])
        else:
            return (torch.zeros(1, 256), torch.zeros(1, 256))
    
    def _get_attention_maps(self):
        """Get attention maps for consistency loss"""
        # Placeholder - would extract from model in practice
        device = next(self.model.parameters()).device
        return (torch.zeros(1, 128, 128, 64, device=device),
                torch.zeros(1, 1000, device=device))
    
    def _update_evaluator(self, predictions, targets):
        """Update evaluator with predictions and targets"""
        # Convert predictions to appropriate format
        pred_dict = {}
        target_dict = {}
        
        for task in ['diagnosis', 'grading', 'subtyping']:
            if task in predictions:
                pred_dict[task] = torch.argmax(predictions[task], dim=1)
                pred_dict[f'{task}_probs'] = F.softmax(predictions[task], dim=1)
                target_dict[task] = targets[task].squeeze()
        
        if 'survival' in predictions:
            # For survival, use risk scores
            pred_dict['risk_scores'] = torch.sum(predictions['survival'], dim=(1, 2))
            target_dict['durations'] = targets['duration'].squeeze()
            target_dict['events'] = targets['event'].squeeze()
        
        # Update evaluator
        for task in ['diagnosis', 'grading', 'subtyping']:
            if task in pred_dict:
                self.evaluator.update(pred_dict, target_dict, task)
        
        if 'risk_scores' in pred_dict:
            self.evaluator.update(pred_dict, target_dict, 'survival')
    
    def _move_batch_to_device(self, batch):
        """Move batch to device"""
        device_batch = {}
        
        # Move modality data
        device_batch['modality_data'] = {}
        for modality, data in batch['modality_data'].items():
            if data is not None:
                device_batch['modality_data'][modality] = data.to(self.device)
            else:
                device_batch['modality_data'][modality] = None
        
        # Move modality masks
        device_batch['modality_masks'] = {}
        for modality, mask in batch['modality_masks'].items():
            device_batch['modality_masks'][modality] = mask.to(self.device)
        
        # Move targets
        device_batch['targets'] = {}
        for key, value in batch['targets'].items():
            device_batch['targets'][key] = value.to(self.device)
        
        # Move gene adjacency
        device_batch['gene_adjacency'] = batch['gene_adjacency'].to(self.device)
        
        # Keep metadata as is
        device_batch['metadata'] = batch['metadata']
        
        return device_batch
    
    def _log_metrics(self, train_metrics, val_metrics, stage, epoch):
        """Log training metrics"""
        # Console logging
        print(f"\nStage {stage}, Epoch {epoch}:")
        print(f"Train Loss: {train_metrics.get('total', train_metrics.get('total_loss', 0)):.4f}")
        print(f"Val Loss: {val_metrics.get('total_loss', 0):.4f}")
        
        # Store in history
        self.training_history[f'stage{stage}_train_loss'].append(
            train_metrics.get('total', train_metrics.get('total_loss', 0)))
        self.training_history[f'stage{stage}_val_loss'].append(
            val_metrics.get('total_loss', 0))
        
        # Wandb logging
        if self.config.experiment.use_wandb:
            log_dict = {}
            
            # Training metrics
            for key, value in train_metrics.items():
                log_dict[f'stage{stage}_train_{key}'] = value
            
            # Validation metrics
            for key, value in val_metrics.items():
                log_dict[f'stage{stage}_val_{key}'] = value
            
            log_dict['epoch'] = epoch
            log_dict['stage'] = stage
            
            wandb.log(log_dict)
    
    def _early_stopping_check(self, val_loss, patience=None):
        """Check for early stopping"""
        if patience is None:
            patience = self.config.experiment.early_stopping_patience
        
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.patience_counter = 0
            return False
        else:
            self.patience_counter = getattr(self, 'patience_counter', 0) + 1
            return self.patience_counter >= patience
    
    def _save_checkpoint(self, epoch, stage):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'stage': stage,
            'model_state_dict': self.model.state_dict(),
            'best_val_loss': self.best_val_loss,
            'training_history': dict(self.training_history),
            'config': self.config
        }
        
        checkpoint_path = os.path.join(
            self.save_dir, f'checkpoint_stage{stage}_epoch{epoch}.pt')
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if hasattr(self, 'patience_counter') and self.patience_counter == 0:
            best_path = os.path.join(self.save_dir, f'best_model_stage{stage}.pt')
            torch.save(checkpoint, best_path)
    
    def train(self):
        """Complete two-stage training"""
        print("Starting UroFusion-X Training...")
        
        # Stage 1: Modality-specific pretraining
        self.stage1_pretrain_modalities()
        
        # Stage 2: Joint training
        self.stage2_joint_training()
        
        # Save final model
        final_checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'training_history': dict(self.training_history),
            'config': self.config
        }
        
        final_path = os.path.join(self.save_dir, 'final_model.pt')
        torch.save(final_checkpoint, final_path)
        
        print(f"Training completed! Models saved to {self.save_dir}")
        
        if self.config.experiment.use_wandb:
            wandb.finish()
    
    def evaluate(self, test_loader=None):
        """Evaluate trained model"""
        if test_loader is None:
            test_loader = self.data_module.test_dataloader()
        
        self.model.eval()
        self.evaluator.reset_all()
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Evaluating"):
                batch = self._move_batch_to_device(batch)
                
                predictions, _ = self._forward_pass(
                    batch['modality_data'], batch['modality_masks'],
                    batch['gene_adjacency'])
                
                self._update_evaluator(predictions, batch['targets'])
        
        # Compute final metrics
        final_metrics = self.evaluator.compute_all(include_bootstrap=True)
        
        return final_metrics


# Example usage
if __name__ == "__main__":
    print("UroFusion-X Trainer implementation completed!")
    print("This module provides two-stage training with:")
    print("1. Stage 1: Modality-specific pretraining")
    print("2. Stage 2: Joint multi-modal training with modality dropout")
    print("3. Comprehensive evaluation with bootstrap confidence intervals")
    print("4. Wandb integration for experiment tracking")
    print("5. Automatic checkpointing and early stopping")
