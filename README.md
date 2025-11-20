# UroFusion-X: A Unified Multimodal Deep Learning Framework for Robust Diagnosis, Subtyping, and Prognosis of Urological Cancers

This repository contains the complete implementation of UroFusion-X, a state-of-the-art multimodal deep learning framework for comprehensive urological cancer analysis.

## 🌟 Key Features

- **Multi-modal Integration**: Seamlessly combines CT/MRI imaging, whole slide images (WSI), genomics, and laboratory data
- **Advanced Architecture**: Implements 3D Swin-UNETR, Transformer MIL, Pathway GNN, and TabTransformer encoders
- **Sophisticated Fusion**: Cross-modal co-attention with gated Product-of-Experts mechanism
- **Multi-task Learning**: Simultaneous diagnosis, grading, molecular subtyping, and survival prediction
- **Robust Training**: Two-stage training with modality-specific pretraining and joint optimization
- **Missing Modality Handling**: Built-in robustness to missing modalities with curriculum dropout
- **Comprehensive Evaluation**: Extensive metrics including AUROC, C-index, Decision Curve Analysis
- **Rich Visualizations**: Attention maps, pathway networks, survival curves, and more

## 📁 Repository Structure

```
UroFusion-X/
├── configs/
│   └── config.yaml                 # Main configuration file
├── src/
│   ├── data/
│   │   ├── preprocessing.py        # Data preprocessing modules
│   │   └── datasets.py            # Dataset loaders with missing modality simulation
│   ├── models/
│   │   ├── encoders.py            # Modality-specific encoders
│   │   ├── fusion.py              # Cross-modal fusion modules
│   │   ├── heads.py               # Multi-task prediction heads
│   │   ├── losses.py              # All loss functions
│   │   └── urofusion_x.py         # Complete UroFusion-X model
│   ├── training/
│   │   └── trainer.py             # Two-stage training implementation
│   ├── evaluation/
│   │   └── metrics.py             # Comprehensive evaluation metrics
│   └── visualization/
│       └── visualizers.py         # Visualization and dashboard tools
├── train.py                       # Main training script
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd UroFusion-X

# Create virtual environment
python -m venv urofusion_env
source urofusion_env/bin/activate  # On Windows: urofusion_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Basic Training

```bash
# Full training with default configuration
python train.py --mode full

# Debug mode (faster, for testing)
python train.py --mode full --debug

# Custom experiment name
python train.py --mode full --experiment_name my_experiment
```

### 3. Evaluation

```bash
# Evaluate trained model
python train.py --mode evaluate --model_path experiments/urofusion_x/final_model.pt

# Create visualizations
python train.py --mode evaluate --model_path experiments/urofusion_x/final_model.pt --create_visualizations
```

## 🔧 Advanced Usage

### Ablation Studies

```bash
# Remove specific modalities
python train.py --mode ablation --ablation_type modality --remove_modalities ct mri

# Test different fusion strategies
python train.py --mode ablation --ablation_type fusion

# Remove auxiliary losses
python train.py --mode ablation --ablation_type loss
```

### Missing Modality Robustness

```bash
# Test robustness to missing modalities
python train.py --mode missing_modality

# Test specific missing patterns
python train.py --mode missing_modality --missing_patterns "['ct']" "['wsi', 'genomics']"
```

### Custom Configuration

Modify `configs/config.yaml` to customize:

- **Data paths and preprocessing parameters**
- **Model architecture (encoder dimensions, fusion settings)**
- **Training hyperparameters (learning rates, batch sizes)**
- **Loss function weights**
- **Evaluation metrics**

Example configuration changes:

```yaml
# Modify model architecture
model:
  imaging_encoder:
    img_size: [256, 256, 128]  # Higher resolution
    out_channels: 768          # Larger features
  
  fusion:
    fusion_dim: 768            # Match encoder output
    use_co_attention: true     # Enable cross-modal attention

# Adjust training parameters
training:
  stage2:
    batch_size: 8              # Smaller batch for larger images
    lr: 1e-5                   # Lower learning rate
    modality_dropout: 0.4      # Higher dropout for robustness
```

## 📊 Model Architecture

### Modality-Specific Encoders

1. **3D Swin-UNETR** for CT/MRI imaging
   - Hierarchical vision transformer for 3D medical images
   - MAE pretraining for improved representations
   - Handles variable input sizes and spacing

2. **Transformer MIL** for whole slide images
   - ViT-based patch encoder with attention pooling
   - Handles variable number of patches
   - Spatial attention for interpretability

3. **Pathway GNN** for genomics data
   - Graph neural network using biological pathway connections
   - KEGG/Reactome/BioCarta pathway databases
   - Attention-based pathway aggregation

4. **TabTransformer** for laboratory data
   - Transformer architecture for tabular data
   - Handles missing values with MICE imputation
   - Feature-wise attention mechanism

### Fusion Module

- **Cross-modal Co-attention**: Learns interactions between modalities
- **Gated Product-of-Experts**: Adaptive modality weighting
- **Modality Dropout**: Training-time robustness to missing data

### Multi-task Heads

- **Diagnosis**: 3-class classification (Normal/Benign/Malignant)
- **Grading**: 4-class tumor grading (G1-G4)
- **Molecular Subtyping**: 5-class molecular classification
- **Survival Prediction**: DeepHit for competing risks analysis

## 📈 Training Strategy

### Stage 1: Modality-Specific Pretraining
- Individual encoder training with reconstruction objectives
- MAE pretraining for imaging encoder
- Contrastive learning for pathology patches
- Masked modeling for genomics and lab data

### Stage 2: Joint Multi-modal Training
- End-to-end training with all loss functions
- Curriculum modality dropout (starts high, decreases over time)
- Multi-task optimization with uncertainty weighting
- Cross-modal consistency regularization

## 🎯 Loss Functions

1. **Classification Losses**: Cross-entropy with label smoothing
2. **Survival Losses**: Cox partial likelihood + DeepHit
3. **Contrastive Loss**: InfoNCE for patient-level alignment
4. **Consistency Loss**: Anatomy-pathology attention alignment
5. **Regularization**: L2 weight decay

## 📊 Evaluation Metrics

### Classification Tasks
- AUROC, AUPRC, F1-score
- Expected Calibration Error (ECE)
- Confusion matrices and classification reports

### Survival Analysis
- Concordance Index (C-index)
- Integrated AUC (iAUC)
- Integrated Brier Score (IBS)
- Time-dependent AUC

### Clinical Utility
- Decision Curve Analysis (DCA)
- Net benefit calculations
- Risk stratification analysis

## 🖼️ Visualizations

The framework provides comprehensive visualization tools:

### Attention Maps
- 3D imaging attention overlays
- WSI patch attention heatmaps
- Cross-modal attention matrices

### Genomic Analysis
- Pathway network visualizations
- Gene importance rankings
- Expression heatmaps with clustering

### Survival Analysis
- Kaplan-Meier curves with confidence intervals
- Risk stratification plots
- C-index evolution during training

### Model Interpretability
- Feature embedding visualizations (t-SNE, UMAP)
- Modality contribution analysis
- Decision boundary analysis

## 🔬 Dummy Data Generation

The implementation includes sophisticated dummy data generators that simulate:

- **Multi-center cohorts** with realistic patient distributions
- **Missing modality patterns** reflecting real-world scenarios
- **Correlated outcomes** between different tasks
- **Realistic data characteristics** (image textures, gene expression patterns, lab value ranges)

## 🛠️ Customization

### Adding New Modalities

1. Create encoder in `src/models/encoders.py`
2. Add preprocessing in `src/data/preprocessing.py`
3. Update fusion module dimensions
4. Modify configuration files

### Custom Loss Functions

1. Implement in `src/models/losses.py`
2. Add to `MultiTaskLoss` class
3. Update configuration weights

### New Evaluation Metrics

1. Add to `src/evaluation/metrics.py`
2. Update `ComprehensiveEvaluator`
3. Include in visualization dashboard

## 📝 Configuration Reference

### Key Configuration Sections

```yaml
data:
  modalities: [ct, mri, wsi, genomics, lab]
  centers: [center_A, center_B, center_C, center_D]
  missing_prob: 0.3

preprocessing:
  imaging:
    target_size: [128, 128, 64]
    normalization: z_score
  wsi:
    patch_size: 224
    max_patches: 1000
    macenko_normalize: true

model:
  fusion:
    fusion_dim: 512
    use_co_attention: true
    gating_mechanism: sigmoid

training:
  stage1:
    epochs: 50
    lr: 1e-4
  stage2:
    epochs: 100
    lr: 5e-5
    modality_dropout: 0.3

loss:
  diagnosis_weight: 1.0
  survival_weight: 2.0
  contrastive_weight: 0.5
```

## 🐛 Troubleshooting

### Common Issues

1. **CUDA out of memory**
   - Reduce batch size in config
   - Use gradient checkpointing
   - Enable mixed precision training

2. **Slow data loading**
   - Increase `num_workers`
   - Use SSD storage
   - Preprocess data offline

3. **Poor convergence**
   - Adjust learning rates
   - Check data preprocessing
   - Increase warmup epochs

### Debug Mode

Use `--debug` flag for quick testing:
- Reduced dataset size
- Fewer training epochs
- Disabled wandb logging
- Single worker data loading

## 📚 Citation

If you use this code in your research, please cite:

```bibtex
@article{urofusion_x_2024,
  title={UroFusion-X: A Unified Multimodal Deep Learning Framework for Robust Diagnosis, Subtyping, and Prognosis of Urological Cancers},
  author={[Author Names]},
  journal={[Journal Name]},
  year={2024}
}
```

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

We welcome contributions! Please see CONTRIBUTING.md for guidelines.

## 📞 Support

For questions and support:
- Open an issue on GitHub
- Check the documentation
- Contact the authors

## 🔄 Updates

- **v1.0.0**: Initial release with complete implementation
- **v1.1.0**: Added visualization dashboard
- **v1.2.0**: Enhanced missing modality handling

---

**UroFusion-X** represents a significant advancement in multimodal deep learning for medical applications, providing a robust and interpretable framework for comprehensive urological cancer analysis.
