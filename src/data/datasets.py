"""
Dummy dataset loaders for UroFusion-X
Simulates multi-center cohorts with missing modalities for testing
"""

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import os
import json
from typing import Dict, List, Optional, Tuple, Any
import random
from sklearn.model_selection import train_test_split
from collections import defaultdict


class UroFusionDataset(Dataset):
    """Main dataset class for UroFusion-X with multi-modal data"""
    
    def __init__(self, data_dir="data/", split="train", centers=None, 
                 modalities=None, missing_prob=0.3, transform=None,
                 img_size=[128, 128, 64], num_patches=1000, num_genes=2000,
                 num_lab_features=50):
        
        self.data_dir = data_dir
        self.split = split
        self.centers = centers or ["center_A", "center_B", "center_C", "center_D"]
        self.modalities = modalities or ["ct", "mri", "wsi", "genomics", "lab"]
        self.missing_prob = missing_prob
        self.transform = transform
        
        # Data dimensions
        self.img_size = img_size
        self.num_patches = num_patches
        self.num_genes = num_genes
        self.num_lab_features = num_lab_features
        
        # Generate dummy data
        self.samples = self._generate_dummy_data()
        
        # Create adjacency matrix for genomics (pathway connections)
        self.gene_adjacency = self._create_gene_adjacency()
        
        print(f"Created {split} dataset with {len(self.samples)} samples")
        print(f"Centers: {self.centers}")
        print(f"Modalities: {self.modalities}")
    
    def _generate_dummy_data(self):
        """Generate dummy multi-modal data samples"""
        np.random.seed(42 if self.split == "train" else 123)
        
        # Number of samples per split
        n_samples = {
            "train": 1000,
            "val": 200,
            "test": 300
        }[self.split]
        
        samples = []
        
        for i in range(n_samples):
            sample = {
                'patient_id': f"{self.split}_patient_{i:04d}",
                'center': np.random.choice(self.centers),
                'age': np.random.randint(40, 85),
                'gender': np.random.choice([0, 1]),  # 0=female, 1=male
            }
            
            # Generate labels with some correlation
            # Diagnosis: 0=normal, 1=benign, 2=malignant
            diagnosis_probs = [0.3, 0.4, 0.3]
            sample['diagnosis'] = np.random.choice(3, p=diagnosis_probs)
            
            # Grading (only for malignant cases): 0=G1, 1=G2, 2=G3, 3=G4
            if sample['diagnosis'] == 2:  # Malignant
                grade_probs = [0.2, 0.3, 0.3, 0.2]
                sample['grading'] = np.random.choice(4, p=grade_probs)
            else:
                sample['grading'] = -1  # No grading for non-malignant
            
            # Molecular subtyping (for malignant cases)
            if sample['diagnosis'] == 2:
                sample['subtyping'] = np.random.choice(5)
            else:
                sample['subtyping'] = -1
            
            # Survival data
            # Generate survival time (months) - higher grade = shorter survival
            if sample['diagnosis'] == 2 and sample['grading'] != -1:
                base_survival = 60 - sample['grading'] * 10  # Base survival decreases with grade
            else:
                base_survival = 80
            
            sample['duration'] = np.random.exponential(base_survival)
            sample['event'] = np.random.choice([0, 1], p=[0.3, 0.7])  # 0=censored, 1=event
            
            # Determine available modalities (simulate missing data)
            available_modalities = []
            for modality in self.modalities:
                # Different centers have different modality availability patterns
                center_bias = {
                    "center_A": {"ct": 0.95, "mri": 0.8, "wsi": 0.9, "genomics": 0.7, "lab": 0.98},
                    "center_B": {"ct": 0.85, "mri": 0.9, "wsi": 0.85, "genomics": 0.8, "lab": 0.95},
                    "center_C": {"ct": 0.9, "mri": 0.7, "wsi": 0.95, "genomics": 0.6, "lab": 0.9},
                    "center_D": {"ct": 0.8, "mri": 0.85, "wsi": 0.8, "genomics": 0.75, "lab": 0.92}
                }
                
                prob = center_bias[sample['center']].get(modality, 0.8)
                if np.random.random() > self.missing_prob * (1 - prob):
                    available_modalities.append(modality)
            
            sample['available_modalities'] = available_modalities
            samples.append(sample)
        
        return samples
    
    def _create_gene_adjacency(self):
        """Create adjacency matrix for gene pathway connections"""
        np.random.seed(42)
        
        # Create sparse adjacency matrix (pathway-based connections)
        adjacency = np.zeros((self.num_genes, self.num_genes))
        
        # Simulate pathway clusters
        num_pathways = 50
        genes_per_pathway = self.num_genes // num_pathways
        
        for pathway_idx in range(num_pathways):
            start_idx = pathway_idx * genes_per_pathway
            end_idx = min((pathway_idx + 1) * genes_per_pathway, self.num_genes)
            
            # Connect genes within the same pathway
            for i in range(start_idx, end_idx):
                for j in range(start_idx, end_idx):
                    if i != j and np.random.random() < 0.3:  # 30% connectivity within pathway
                        adjacency[i, j] = 1
        
        # Add some cross-pathway connections
        for _ in range(self.num_genes * 2):
            i, j = np.random.choice(self.num_genes, 2, replace=False)
            if np.random.random() < 0.05:  # 5% cross-pathway connectivity
                adjacency[i, j] = 1
                adjacency[j, i] = 1
        
        return torch.FloatTensor(adjacency)
    
    def _generate_modality_data(self, sample, modality):
        """Generate dummy data for a specific modality"""
        patient_seed = hash(sample['patient_id']) % 1000000
        np.random.seed(patient_seed)
        
        if modality == "ct":
            # Generate 3D CT volume
            ct_volume = np.random.randn(*self.img_size) * 0.5
            
            # Add some structure based on diagnosis
            if sample['diagnosis'] == 2:  # Malignant
                # Add tumor-like structure
                center = [s // 2 for s in self.img_size]
                size = np.random.randint(10, 20)
                
                for i in range(max(0, center[0] - size), min(self.img_size[0], center[0] + size)):
                    for j in range(max(0, center[1] - size), min(self.img_size[1], center[1] + size)):
                        for k in range(max(0, center[2] - size//2), min(self.img_size[2], center[2] + size//2)):
                            distance = ((i - center[0])**2 + (j - center[1])**2 + (k - center[2])**2)**0.5
                            if distance < size:
                                ct_volume[i, j, k] += 1.5 * np.exp(-distance / 5)
            
            return torch.FloatTensor(ct_volume).unsqueeze(0)  # Add channel dimension
        
        elif modality == "mri":
            # Generate 3D MRI volume (similar to CT but different characteristics)
            mri_volume = np.random.randn(*self.img_size) * 0.3
            
            # Add T1/T2 weighted characteristics
            if sample['diagnosis'] == 2:
                center = [s // 2 for s in self.img_size]
                size = np.random.randint(8, 15)
                
                for i in range(max(0, center[0] - size), min(self.img_size[0], center[0] + size)):
                    for j in range(max(0, center[1] - size), min(self.img_size[1], center[1] + size)):
                        for k in range(max(0, center[2] - size//2), min(self.img_size[2], center[2] + size//2)):
                            distance = ((i - center[0])**2 + (j - center[1])**2 + (k - center[2])**2)**0.5
                            if distance < size:
                                mri_volume[i, j, k] += 1.2 * np.exp(-distance / 4)
            
            return torch.FloatTensor(mri_volume).unsqueeze(0)
        
        elif modality == "wsi":
            # Generate patch features (simulating extracted patches from WSI)
            num_patches = np.random.randint(50, self.num_patches)
            
            # Base patch features
            patch_features = np.random.randn(num_patches, 3, 224, 224) * 0.5
            
            # Add pathology-specific patterns
            if sample['diagnosis'] == 2:  # Malignant
                # Add more heterogeneous patterns
                for i in range(num_patches):
                    if np.random.random() < 0.4:  # 40% of patches show malignant features
                        # Add texture patterns
                        patch_features[i] += np.random.randn(3, 224, 224) * 0.3
                        
                        # Add color variations (H&E staining variations)
                        patch_features[i, 0] += np.random.randn(224, 224) * 0.2  # Hematoxylin
                        patch_features[i, 1] += np.random.randn(224, 224) * 0.15  # Eosin
            
            # Pad or truncate to fixed size
            if num_patches < self.num_patches:
                padding = np.zeros((self.num_patches - num_patches, 3, 224, 224))
                patch_features = np.concatenate([patch_features, padding], axis=0)
            else:
                patch_features = patch_features[:self.num_patches]
            
            return torch.FloatTensor(patch_features)
        
        elif modality == "genomics":
            # Generate gene expression data
            gene_expression = np.random.lognormal(mean=5, sigma=1, size=self.num_genes)
            
            # Add disease-specific expression patterns
            if sample['diagnosis'] == 2:  # Malignant
                # Simulate oncogenes and tumor suppressors
                oncogenes = np.random.choice(self.num_genes, size=50, replace=False)
                tumor_suppressors = np.random.choice(self.num_genes, size=30, replace=False)
                
                gene_expression[oncogenes] *= np.random.uniform(2, 5, size=len(oncogenes))  # Upregulated
                gene_expression[tumor_suppressors] *= np.random.uniform(0.1, 0.5, size=len(tumor_suppressors))  # Downregulated
            
            return torch.FloatTensor(gene_expression)
        
        elif modality == "lab":
            # Generate laboratory values
            lab_values = np.random.randn(self.num_lab_features) * 0.5
            
            # Add some clinical correlations
            if sample['diagnosis'] == 2:  # Malignant
                # Simulate tumor markers
                lab_values[:10] += np.random.randn(10) * 1.5  # Elevated tumor markers
                
                # Simulate inflammatory markers
                lab_values[10:15] += np.random.randn(5) * 1.0
            
            # Add age-related changes
            age_factor = (sample['age'] - 50) / 35.0  # Normalize age
            lab_values[15:25] += age_factor * np.random.randn(10) * 0.3
            
            # Add some missing values (will be imputed during preprocessing)
            missing_mask = np.random.random(self.num_lab_features) < 0.1  # 10% missing
            lab_values[missing_mask] = np.nan
            
            return torch.FloatTensor(lab_values)
        
        else:
            raise ValueError(f"Unknown modality: {modality}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load modality data
        modality_data = {}
        modality_masks = {}
        
        for modality in self.modalities:
            if modality in sample['available_modalities']:
                modality_data[modality] = self._generate_modality_data(sample, modality)
                modality_masks[modality] = 1.0
            else:
                modality_data[modality] = None
                modality_masks[modality] = 0.0
        
        # Create targets
        targets = {
            'diagnosis': torch.LongTensor([sample['diagnosis']]),
            'grading': torch.LongTensor([max(0, sample['grading'])]),  # Use 0 for non-applicable
            'subtyping': torch.LongTensor([max(0, sample['subtyping'])]),
            'duration': torch.FloatTensor([sample['duration']]),
            'event': torch.LongTensor([sample['event']])
        }
        
        # Additional metadata
        metadata = {
            'patient_id': sample['patient_id'],
            'center': sample['center'],
            'age': sample['age'],
            'gender': sample['gender'],
            'available_modalities': sample['available_modalities']
        }
        
        return {
            'modality_data': modality_data,
            'modality_masks': modality_masks,
            'targets': targets,
            'metadata': metadata,
            'gene_adjacency': self.gene_adjacency
        }


class MultiCenterDataModule:
    """Data module for multi-center experiments"""
    
    def __init__(self, config):
        self.config = config
        self.data_config = config.data
        self.preprocessing_config = config.preprocessing
        
        # Initialize datasets
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        
        self.setup()
    
    def setup(self):
        """Setup train/val/test datasets"""
        # Create datasets for each split
        self.train_dataset = UroFusionDataset(
            data_dir=self.data_config.root_dir,
            split="train",
            centers=self.data_config.centers,
            modalities=self.data_config.modalities,
            missing_prob=0.2,  # Lower missing rate for training
            img_size=self.preprocessing_config.imaging.target_size,
            num_patches=self.preprocessing_config.wsi.max_patches,
            num_genes=self.preprocessing_config.genomics.top_genes,
            num_lab_features=50
        )
        
        self.val_dataset = UroFusionDataset(
            data_dir=self.data_config.root_dir,
            split="val",
            centers=self.data_config.centers,
            modalities=self.data_config.modalities,
            missing_prob=0.3,  # Moderate missing rate for validation
            img_size=self.preprocessing_config.imaging.target_size,
            num_patches=self.preprocessing_config.wsi.max_patches,
            num_genes=self.preprocessing_config.genomics.top_genes,
            num_lab_features=50
        )
        
        self.test_dataset = UroFusionDataset(
            data_dir=self.data_config.root_dir,
            split="test",
            centers=self.data_config.centers,
            modalities=self.data_config.modalities,
            missing_prob=0.4,  # Higher missing rate for testing robustness
            img_size=self.preprocessing_config.imaging.target_size,
            num_patches=self.preprocessing_config.wsi.max_patches,
            num_genes=self.preprocessing_config.genomics.top_genes,
            num_lab_features=50
        )
    
    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.config.training.stage2.batch_size,
            shuffle=True,
            num_workers=self.data_config.num_workers,
            pin_memory=self.data_config.pin_memory,
            collate_fn=self.collate_fn
        )
    
    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.config.training.stage2.batch_size,
            shuffle=False,
            num_workers=self.data_config.num_workers,
            pin_memory=self.data_config.pin_memory,
            collate_fn=self.collate_fn
        )
    
    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.config.training.stage2.batch_size,
            shuffle=False,
            num_workers=self.data_config.num_workers,
            pin_memory=self.data_config.pin_memory,
            collate_fn=self.collate_fn
        )
    
    def collate_fn(self, batch):
        """Custom collate function to handle missing modalities"""
        batch_size = len(batch)
        
        # Initialize batch dictionaries
        batch_modality_data = {modality: [] for modality in self.data_config.modalities}
        batch_modality_masks = {modality: [] for modality in self.data_config.modalities}
        batch_targets = defaultdict(list)
        batch_metadata = []
        
        # Collect data from all samples
        for sample in batch:
            # Modality data
            for modality in self.data_config.modalities:
                if sample['modality_data'][modality] is not None:
                    batch_modality_data[modality].append(sample['modality_data'][modality])
                    batch_modality_masks[modality].append(1.0)
                else:
                    # Create zero tensor for missing modality
                    if modality in ['ct', 'mri']:
                        zero_tensor = torch.zeros(1, *self.preprocessing_config.imaging.target_size)
                    elif modality == 'wsi':
                        zero_tensor = torch.zeros(self.preprocessing_config.wsi.max_patches, 3, 224, 224)
                    elif modality == 'genomics':
                        zero_tensor = torch.zeros(self.preprocessing_config.genomics.top_genes)
                    elif modality == 'lab':
                        zero_tensor = torch.zeros(50)
                    
                    batch_modality_data[modality].append(zero_tensor)
                    batch_modality_masks[modality].append(0.0)
            
            # Targets
            for key, value in sample['targets'].items():
                batch_targets[key].append(value)
            
            # Metadata
            batch_metadata.append(sample['metadata'])
        
        # Stack tensors
        for modality in self.data_config.modalities:
            if batch_modality_data[modality]:
                batch_modality_data[modality] = torch.stack(batch_modality_data[modality])
                batch_modality_masks[modality] = torch.FloatTensor(batch_modality_masks[modality])
        
        for key in batch_targets:
            batch_targets[key] = torch.cat(batch_targets[key])
        
        # Gene adjacency (same for all samples)
        gene_adjacency = batch[0]['gene_adjacency']
        
        return {
            'modality_data': batch_modality_data,
            'modality_masks': batch_modality_masks,
            'targets': dict(batch_targets),
            'metadata': batch_metadata,
            'gene_adjacency': gene_adjacency
        }


class MissingModalityTestDataset(Dataset):
    """Dataset for testing missing modality robustness"""
    
    def __init__(self, base_dataset, missing_patterns=None):
        self.base_dataset = base_dataset
        
        if missing_patterns is None:
            # Default missing patterns for systematic evaluation
            self.missing_patterns = [
                [],  # All modalities available
                ['ct'],  # Missing CT
                ['mri'],  # Missing MRI
                ['wsi'],  # Missing WSI
                ['genomics'],  # Missing genomics
                ['lab'],  # Missing lab
                ['ct', 'mri'],  # Missing both imaging
                ['genomics', 'lab'],  # Missing both clinical
                ['ct', 'wsi'],  # Missing CT and WSI
                ['mri', 'genomics'],  # Missing MRI and genomics
                ['ct', 'mri', 'wsi'],  # Only genomics and lab
                ['genomics', 'lab', 'wsi'],  # Only imaging
            ]
        else:
            self.missing_patterns = missing_patterns
    
    def __len__(self):
        return len(self.base_dataset) * len(self.missing_patterns)
    
    def __getitem__(self, idx):
        # Get base sample and missing pattern
        base_idx = idx % len(self.base_dataset)
        pattern_idx = idx // len(self.base_dataset)
        
        sample = self.base_dataset[base_idx]
        missing_modalities = self.missing_patterns[pattern_idx]
        
        # Apply missing pattern
        for modality in missing_modalities:
            if modality in sample['modality_data']:
                sample['modality_data'][modality] = None
                sample['modality_masks'][modality] = 0.0
        
        # Add pattern info to metadata
        sample['metadata']['missing_pattern'] = missing_modalities
        sample['metadata']['pattern_idx'] = pattern_idx
        
        return sample


# Example usage and testing
if __name__ == "__main__":
    print("Testing UroFusion Dataset...")
    
    # Create dummy config
    class DummyConfig:
        def __init__(self):
            self.data = self._data_config()
            self.preprocessing = self._preprocessing_config()
        
        def _data_config(self):
            config = type('Config', (), {})()
            config.root_dir = "data/"
            config.centers = ["center_A", "center_B", "center_C", "center_D"]
            config.modalities = ["ct", "mri", "wsi", "genomics", "lab"]
            config.num_workers = 2
            config.pin_memory = False
            return config
        
        def _preprocessing_config(self):
            config = type('Config', (), {})()
            config.imaging = type('Config', (), {})()
            config.imaging.target_size = [128, 128, 64]
            config.wsi = type('Config', (), {})()
            config.wsi.max_patches = 100
            config.genomics = type('Config', (), {})()
            config.genomics.top_genes = 2000
            return config
    
    # Create config and data module
    config = DummyConfig()
    config.training = type('Config', (), {})()
    config.training.stage2 = type('Config', (), {})()
    config.training.stage2.batch_size = 4
    
    # Test dataset creation
    data_module = MultiCenterDataModule(config)
    
    print(f"Train dataset size: {len(data_module.train_dataset)}")
    print(f"Val dataset size: {len(data_module.val_dataset)}")
    print(f"Test dataset size: {len(data_module.test_dataset)}")
    
    # Test data loading
    train_loader = data_module.train_dataloader()
    batch = next(iter(train_loader))
    
    print(f"\nBatch structure:")
    print(f"Modality data keys: {list(batch['modality_data'].keys())}")
    print(f"Target keys: {list(batch['targets'].keys())}")
    print(f"Batch size: {len(batch['metadata'])}")
    
    # Print modality shapes
    print(f"\nModality shapes:")
    for modality, data in batch['modality_data'].items():
        if data is not None:
            print(f"  {modality}: {data.shape}")
    
    # Test missing modality patterns
    print(f"\nTesting missing modality robustness...")
    missing_test_dataset = MissingModalityTestDataset(data_module.test_dataset)
    print(f"Missing modality test dataset size: {len(missing_test_dataset)}")
    
    # Sample a few patterns
    for i in range(3):
        sample = missing_test_dataset[i * len(data_module.test_dataset)]
        pattern = sample['metadata']['missing_pattern']
        available = [mod for mod in config.data.modalities 
                    if sample['modality_masks'][mod] > 0]
        print(f"Pattern {i}: Missing {pattern}, Available {available}")
    
    print("\nDataset testing completed successfully!")
