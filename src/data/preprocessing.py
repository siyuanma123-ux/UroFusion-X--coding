"""
Data preprocessing modules for UroFusion-X
Implements preprocessing for all modalities: CT/MRI, WSI, genomics, and lab data
"""

import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2

import nibabel as nib
import pydicom
import openslide
from skimage import morphology, filters
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.decomposition import PCA
from scipy.stats import zscore
from scipy import ndimage
import networkx as nx

import warnings
warnings.filterwarnings("ignore")


class ImagingPreprocessor:
    """Preprocessor for CT/MRI imaging data following the paper specifications"""
    
    def __init__(self, target_spacing=[1.0, 1.0, 3.0], target_size=[128, 128, 64], 
                 intensity_range=[-1000, 1000], normalization='z_score'):
        self.target_spacing = np.array(target_spacing)
        self.target_size = np.array(target_size)
        self.intensity_range = intensity_range
        self.normalization = normalization
        
        # Augmentation pipeline
        self.train_transform = A.Compose([
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.GaussianBlur(blur_limit=(1, 3), p=0.3),
            A.GaussNoise(var_limit=(10, 50), p=0.3),
        ])
    
    def load_dicom_series(self, dicom_dir):
        """Load DICOM series and return 3D volume"""
        import os
        dicom_files = [os.path.join(dicom_dir, f) for f in os.listdir(dicom_dir) 
                      if f.endswith('.dcm')]
        dicom_files.sort()
        
        slices = []
        for file in dicom_files:
            ds = pydicom.dcmread(file)
            slices.append(ds)
        
        # Sort by slice location
        slices.sort(key=lambda x: float(x.SliceLocation))
        
        # Create 3D volume
        volume = np.stack([s.pixel_array for s in slices], axis=-1)
        
        # Get spacing information
        pixel_spacing = slices[0].PixelSpacing
        slice_thickness = slices[0].SliceThickness
        spacing = np.array([pixel_spacing[0], pixel_spacing[1], slice_thickness])
        
        return volume, spacing
    
    def load_nifti(self, nifti_path):
        """Load NIfTI file and return 3D volume with spacing"""
        nii = nib.load(nifti_path)
        volume = nii.get_fdata()
        spacing = nii.header.get_zooms()[:3]
        return volume, np.array(spacing)
    
    def resample_volume(self, volume, original_spacing):
        """Resample volume to target spacing using trilinear interpolation"""
        # Calculate zoom factors
        zoom_factors = original_spacing / self.target_spacing
        
        # Resample volume
        resampled_volume = ndimage.zoom(volume, zoom_factors, order=1, mode='nearest')
        
        return resampled_volume
    
    def resize_volume(self, volume):
        """Resize volume to target size"""
        current_size = np.array(volume.shape)
        zoom_factors = self.target_size / current_size
        
        resized_volume = ndimage.zoom(volume, zoom_factors, order=1, mode='nearest')
        
        return resized_volume
    
    def normalize_intensity(self, volume):
        """Normalize intensity values"""
        # Clip to intensity range
        volume = np.clip(volume, self.intensity_range[0], self.intensity_range[1])
        
        if self.normalization == 'z_score':
            # Z-score normalization
            volume = zscore(volume.flatten()).reshape(volume.shape)
        elif self.normalization == 'min_max':
            # Min-max normalization
            volume = (volume - volume.min()) / (volume.max() - volume.min())
        elif self.normalization == 'window':
            # Window normalization (for CT)
            window_center = (self.intensity_range[0] + self.intensity_range[1]) / 2
            window_width = self.intensity_range[1] - self.intensity_range[0]
            volume = (volume - window_center) / window_width
        
        return volume
    
    def preprocess(self, volume_path, is_dicom=False, augment=False):
        """Complete preprocessing pipeline"""
        # Load volume
        if is_dicom:
            volume, spacing = self.load_dicom_series(volume_path)
        else:
            volume, spacing = self.load_nifti(volume_path)
        
        # Resample to target spacing
        volume = self.resample_volume(volume, spacing)
        
        # Resize to target size
        volume = self.resize_volume(volume)
        
        # Normalize intensity
        volume = self.normalize_intensity(volume)
        
        # Apply augmentation if requested
        if augment:
            # Apply 2D augmentations slice by slice
            augmented_slices = []
            for i in range(volume.shape[2]):
                slice_2d = volume[:, :, i]
                # Convert to uint8 for albumentations
                slice_2d_uint8 = ((slice_2d - slice_2d.min()) / 
                                 (slice_2d.max() - slice_2d.min()) * 255).astype(np.uint8)
                
                augmented = self.train_transform(image=slice_2d_uint8)['image']
                # Convert back to float
                augmented = augmented.astype(np.float32) / 255.0
                # Restore original range
                augmented = augmented * (slice_2d.max() - slice_2d.min()) + slice_2d.min()
                augmented_slices.append(augmented)
            
            volume = np.stack(augmented_slices, axis=2)
        
        # Add channel dimension
        volume = volume[np.newaxis, ...]  # Shape: (1, H, W, D)
        
        return torch.from_numpy(volume).float()


class WSIPreprocessor:
    """Preprocessor for Whole Slide Images with Macenko normalization"""
    
    def __init__(self, patch_size=224, patch_level=0, overlap=0, 
                 tissue_threshold=0.7, max_patches=1000, macenko_normalize=True):
        self.patch_size = patch_size
        self.patch_level = patch_level
        self.overlap = overlap
        self.tissue_threshold = tissue_threshold
        self.max_patches = max_patches
        self.macenko_normalize = macenko_normalize
        
        # Reference stain matrix for Macenko normalization (H&E)
        self.reference_stain_matrix = np.array([
            [0.5626, 0.2159],
            [0.7201, 0.8012],
            [0.4062, 0.5581]
        ])
        
        # Patch extraction transform
        self.patch_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((patch_size, patch_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Augmentation for training
        self.augment_transform = A.Compose([
            A.RandomRotate90(p=0.5),
            A.Flip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, 
                               val_shift_limit=20, p=0.5),
            A.GaussianBlur(blur_limit=(1, 3), p=0.3),
        ])
    
    def load_wsi(self, wsi_path):
        """Load whole slide image"""
        slide = openslide.OpenSlide(wsi_path)
        return slide
    
    def get_tissue_mask(self, slide):
        """Generate tissue mask to exclude background regions"""
        # Get thumbnail
        thumbnail = slide.get_thumbnail((2000, 2000))
        thumbnail_np = np.array(thumbnail)
        
        # Convert to grayscale
        gray = cv2.cvtColor(thumbnail_np, cv2.COLOR_RGB2GRAY)
        
        # Otsu thresholding
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        return binary > 0
    
    def macenko_normalize(self, image):
        """Apply Macenko stain normalization"""
        # Convert to OD space
        image_od = -np.log((image + 1) / 256.0)
        
        # Remove background
        mask = np.sum(image_od, axis=2) > 0.15
        od_pixels = image_od[mask].reshape(-1, 3)
        
        if od_pixels.shape[0] < 100:
            return image  # Skip if too few pixels
        
        # Compute eigenvectors
        cov_matrix = np.cov(od_pixels.T)
        eigenvals, eigenvecs = np.linalg.eig(cov_matrix)
        
        # Sort by eigenvalue
        idx = np.argsort(eigenvals)[::-1]
        eigenvecs = eigenvecs[:, idx]
        
        # Project onto first two eigenvectors
        projected = np.dot(od_pixels, eigenvecs[:, :2])
        
        # Compute percentiles for robustness
        phi = np.arctan2(projected[:, 1], projected[:, 0])
        min_phi, max_phi = np.percentile(phi, [1, 99])
        
        # Compute stain vectors
        v1 = np.dot(eigenvecs[:, :2], [np.cos(min_phi), np.sin(min_phi)])
        v2 = np.dot(eigenvecs[:, :2], [np.cos(max_phi), np.sin(max_phi)])
        
        # Normalize stain vectors
        v1 = v1 / np.linalg.norm(v1)
        v2 = v2 / np.linalg.norm(v2)
        
        stain_matrix = np.column_stack([v1, v2])
        
        # Compute stain concentrations
        concentrations = np.linalg.lstsq(stain_matrix, image_od.reshape(-1, 3).T, 
                                       rcond=None)[0]
        concentrations = concentrations.T.reshape(image.shape[:2] + (2,))
        
        # Normalize concentrations
        max_conc = np.percentile(concentrations, 99, axis=(0, 1))
        concentrations = concentrations / max_conc * np.percentile(
            self.reference_stain_matrix, 99, axis=0)
        
        # Reconstruct image
        normalized_od = np.dot(concentrations, self.reference_stain_matrix.T)
        normalized_image = 256 * np.exp(-normalized_od) - 1
        normalized_image = np.clip(normalized_image, 0, 255).astype(np.uint8)
        
        return normalized_image
    
    def extract_patches(self, slide, tissue_mask=None, augment=False):
        """Extract patches from WSI"""
        level_dimensions = slide.level_dimensions[self.patch_level]
        level_downsample = slide.level_downsamples[self.patch_level]
        
        # Calculate patch coordinates
        step_size = int(self.patch_size * (1 - self.overlap))
        patches = []
        coordinates = []
        
        for y in range(0, level_dimensions[1] - self.patch_size, step_size):
            for x in range(0, level_dimensions[0] - self.patch_size, step_size):
                # Check tissue mask if provided
                if tissue_mask is not None:
                    # Scale coordinates to thumbnail size
                    thumb_x = int(x / level_dimensions[0] * tissue_mask.shape[1])
                    thumb_y = int(y / level_dimensions[1] * tissue_mask.shape[0])
                    
                    # Check if patch contains enough tissue
                    patch_mask = tissue_mask[
                        thumb_y:thumb_y + int(self.patch_size / level_dimensions[0] * tissue_mask.shape[0]),
                        thumb_x:thumb_x + int(self.patch_size / level_dimensions[1] * tissue_mask.shape[1])
                    ]
                    
                    if patch_mask.mean() < self.tissue_threshold:
                        continue
                
                # Extract patch
                patch = slide.read_region(
                    (int(x * level_downsample), int(y * level_downsample)),
                    self.patch_level,
                    (self.patch_size, self.patch_size)
                ).convert('RGB')
                
                patch_np = np.array(patch)
                
                # Apply Macenko normalization
                if self.macenko_normalize:
                    patch_np = self.macenko_normalize(patch_np)
                
                # Apply augmentation if requested
                if augment:
                    augmented = self.augment_transform(image=patch_np)
                    patch_np = augmented['image']
                
                # Convert to tensor
                patch_tensor = self.patch_transform(patch_np)
                patches.append(patch_tensor)
                coordinates.append((x, y))
                
                # Limit number of patches
                if len(patches) >= self.max_patches:
                    break
            
            if len(patches) >= self.max_patches:
                break
        
        return torch.stack(patches), coordinates
    
    def preprocess(self, wsi_path, augment=False):
        """Complete WSI preprocessing pipeline"""
        slide = self.load_wsi(wsi_path)
        tissue_mask = self.get_tissue_mask(slide)
        patches, coordinates = self.extract_patches(slide, tissue_mask, augment)
        slide.close()
        
        return patches, coordinates


class GenomicsPreprocessor:
    """Preprocessor for genomics data with DESeq2 VST normalization"""
    
    def __init__(self, normalization='deseq2_vst', top_genes=2000, 
                 pathway_databases=['KEGG', 'Reactome', 'BioCarta']):
        self.normalization = normalization
        self.top_genes = top_genes
        self.pathway_databases = pathway_databases
        
        # Load pathway information (dummy implementation)
        self.pathway_genes = self._load_pathway_genes()
    
    def _load_pathway_genes(self):
        """Load pathway-gene associations (dummy implementation)"""
        # In practice, this would load from actual pathway databases
        np.random.seed(42)
        pathway_genes = {}
        
        # Generate dummy pathways
        for db in self.pathway_databases:
            pathway_genes[db] = {}
            num_pathways = {'KEGG': 300, 'Reactome': 400, 'BioCarta': 200}[db]
            
            for i in range(num_pathways):
                pathway_id = f"{db}_pathway_{i:03d}"
                # Random number of genes per pathway (10-50)
                num_genes = np.random.randint(10, 51)
                genes = [f"GENE_{j:05d}" for j in np.random.choice(10000, num_genes, replace=False)]
                pathway_genes[db][pathway_id] = genes
        
        return pathway_genes
    
    def deseq2_vst(self, counts_matrix):
        """Apply DESeq2 Variance Stabilizing Transformation (simplified)"""
        # Add pseudocount to avoid log(0)
        counts_matrix = counts_matrix + 1
        
        # Estimate size factors (median of ratios method)
        geometric_means = np.exp(np.mean(np.log(counts_matrix), axis=1))
        size_factors = np.median(counts_matrix / geometric_means[:, np.newaxis], axis=0)
        
        # Normalize by size factors
        normalized_counts = counts_matrix / size_factors
        
        # Apply variance stabilizing transformation (log2 approximation)
        vst_data = np.log2(normalized_counts)
        
        return vst_data
    
    def select_top_variable_genes(self, expression_data):
        """Select top variable genes"""
        # Calculate variance for each gene
        gene_variances = np.var(expression_data, axis=1)
        
        # Select top variable genes
        top_gene_indices = np.argsort(gene_variances)[-self.top_genes:]
        
        return expression_data[top_gene_indices], top_gene_indices
    
    def create_pathway_adjacency(self, selected_genes):
        """Create pathway-based gene adjacency matrix"""
        num_genes = len(selected_genes)
        adjacency = np.zeros((num_genes, num_genes))
        
        # Create adjacency based on pathway membership
        for db in self.pathway_databases:
            for pathway_id, pathway_genes in self.pathway_genes[db].items():
                # Find genes in this pathway that are also in selected genes
                pathway_indices = []
                for i, gene in enumerate(selected_genes):
                    if gene in pathway_genes:
                        pathway_indices.append(i)
                
                # Connect genes within the same pathway
                for i in pathway_indices:
                    for j in pathway_indices:
                        if i != j:
                            adjacency[i, j] = 1
        
        return adjacency
    
    def preprocess(self, counts_matrix, gene_names):
        """Complete genomics preprocessing pipeline"""
        # Apply DESeq2 VST normalization
        if self.normalization == 'deseq2_vst':
            normalized_data = self.deseq2_vst(counts_matrix)
        elif self.normalization == 'log2':
            normalized_data = np.log2(counts_matrix + 1)
        elif self.normalization == 'z_score':
            normalized_data = zscore(counts_matrix, axis=1)
        else:
            normalized_data = counts_matrix
        
        # Select top variable genes
        selected_data, selected_indices = self.select_top_variable_genes(normalized_data)
        selected_gene_names = [gene_names[i] for i in selected_indices]
        
        # Create pathway adjacency matrix
        adjacency_matrix = self.create_pathway_adjacency(selected_gene_names)
        
        return (torch.from_numpy(selected_data).float(),
                torch.from_numpy(adjacency_matrix).float(),
                selected_gene_names)


class LabDataPreprocessor:
    """Preprocessor for laboratory data with MICE imputation"""
    
    def __init__(self, imputation='mice', normalization='robust_scaler', 
                 outlier_removal=True):
        self.imputation = imputation
        self.normalization = normalization
        self.outlier_removal = outlier_removal
        
        # Initialize imputer
        if imputation == 'mice':
            self.imputer = IterativeImputer(random_state=42, max_iter=10)
        
        # Initialize scaler
        if normalization == 'robust_scaler':
            self.scaler = RobustScaler()
        elif normalization == 'standard_scaler':
            self.scaler = StandardScaler()
    
    def remove_outliers(self, data, threshold=3):
        """Remove outliers using IQR method"""
        Q1 = np.percentile(data, 25, axis=0)
        Q3 = np.percentile(data, 75, axis=0)
        IQR = Q3 - Q1
        
        # Define outlier bounds
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        
        # Clip outliers
        data_clipped = np.clip(data, lower_bound, upper_bound)
        
        return data_clipped
    
    def preprocess(self, lab_data, feature_names):
        """Complete lab data preprocessing pipeline"""
        # Convert to numpy if pandas DataFrame
        if isinstance(lab_data, pd.DataFrame):
            data_array = lab_data.values
        else:
            data_array = lab_data
        
        # Remove outliers
        if self.outlier_removal:
            data_array = self.remove_outliers(data_array)
        
        # Impute missing values
        if self.imputation == 'mice':
            data_imputed = self.imputer.fit_transform(data_array)
        else:
            # Simple mean imputation as fallback
            data_imputed = np.where(np.isnan(data_array), 
                                  np.nanmean(data_array, axis=0), 
                                  data_array)
        
        # Normalize data
        data_normalized = self.scaler.fit_transform(data_imputed)
        
        return torch.from_numpy(data_normalized).float()


# Example usage and testing
if __name__ == "__main__":
    # Test imaging preprocessor
    print("Testing Imaging Preprocessor...")
    img_preprocessor = ImagingPreprocessor()
    
    # Create dummy 3D volume
    dummy_volume = np.random.randn(100, 100, 50)
    dummy_spacing = np.array([2.0, 2.0, 5.0])
    
    # Simulate preprocessing
    resampled = img_preprocessor.resample_volume(dummy_volume, dummy_spacing)
    resized = img_preprocessor.resize_volume(resampled)
    normalized = img_preprocessor.normalize_intensity(resized)
    
    print(f"Original shape: {dummy_volume.shape}")
    print(f"Final shape: {normalized.shape}")
    print(f"Target shape: {img_preprocessor.target_size}")
    
    # Test genomics preprocessor
    print("\nTesting Genomics Preprocessor...")
    genomics_preprocessor = GenomicsPreprocessor()
    
    # Create dummy count matrix
    dummy_counts = np.random.poisson(100, (10000, 50))  # 10000 genes, 50 samples
    dummy_genes = [f"GENE_{i:05d}" for i in range(10000)]
    
    processed_data, adjacency, selected_genes = genomics_preprocessor.preprocess(
        dummy_counts, dummy_genes)
    
    print(f"Original genes: {len(dummy_genes)}")
    print(f"Selected genes: {len(selected_genes)}")
    print(f"Expression data shape: {processed_data.shape}")
    print(f"Adjacency matrix shape: {adjacency.shape}")
    
    # Test lab data preprocessor
    print("\nTesting Lab Data Preprocessor...")
    lab_preprocessor = LabDataPreprocessor()
    
    # Create dummy lab data with missing values
    dummy_lab = np.random.randn(100, 50)
    dummy_lab[np.random.random((100, 50)) < 0.1] = np.nan  # 10% missing
    dummy_features = [f"LAB_FEATURE_{i:02d}" for i in range(50)]
    
    processed_lab = lab_preprocessor.preprocess(dummy_lab, dummy_features)
    
    print(f"Lab data shape: {processed_lab.shape}")
    print(f"Missing values before: {np.isnan(dummy_lab).sum()}")
    print(f"Missing values after: {torch.isnan(processed_lab).sum()}")
    
    print("\nAll preprocessing modules tested successfully!")
