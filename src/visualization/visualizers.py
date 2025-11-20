"""
Visualization modules for UroFusion-X
Implements attention maps, genomic pathways, Kaplan-Meier curves, and DCA plots
"""

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import networkx as nx
from lifelines import KaplanMeierFitter
from lifelines.plotting import add_at_risk_counts
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import umap
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist, squareform
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
import warnings
warnings.filterwarnings("ignore")


class AttentionVisualizer:
    """Visualize attention maps from different modalities"""
    
    def __init__(self, figsize=(15, 10)):
        self.figsize = figsize
        plt.style.use('default')
        
    def plot_imaging_attention(self, attention_map, original_image=None, 
                             slice_idx=None, title="Imaging Attention"):
        """
        Visualize 3D imaging attention maps
        Args:
            attention_map: 3D attention map [H, W, D] or 4D [B, H, W, D]
            original_image: Original image for overlay
            slice_idx: Specific slice to visualize
        """
        if isinstance(attention_map, torch.Tensor):
            attention_map = attention_map.cpu().numpy()
        
        if attention_map.ndim == 4:
            attention_map = attention_map[0]  # Take first sample
        
        if original_image is not None and isinstance(original_image, torch.Tensor):
            original_image = original_image.cpu().numpy()
            if original_image.ndim == 4:
                original_image = original_image[0]
        
        H, W, D = attention_map.shape
        
        if slice_idx is None:
            # Show middle slices
            slice_indices = [D//4, D//2, 3*D//4]
        else:
            slice_indices = [slice_idx] if isinstance(slice_idx, int) else slice_idx
        
        fig, axes = plt.subplots(2, len(slice_indices), figsize=self.figsize)
        if len(slice_indices) == 1:
            axes = axes.reshape(2, 1)
        
        for i, idx in enumerate(slice_indices):
            # Original image
            if original_image is not None:
                axes[0, i].imshow(original_image[:, :, idx], cmap='gray')
                axes[0, i].set_title(f'Original Slice {idx}')
            else:
                axes[0, i].axis('off')
            
            # Attention map
            im = axes[1, i].imshow(attention_map[:, :, idx], cmap='hot', alpha=0.8)
            axes[1, i].set_title(f'Attention Slice {idx}')
            
            # Add colorbar
            plt.colorbar(im, ax=axes[1, i], fraction=0.046, pad=0.04)
            
            # Remove ticks
            for ax in axes[:, i]:
                ax.set_xticks([])
                ax.set_yticks([])
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        
        return fig
    
    def plot_wsi_attention(self, attention_weights, patch_coordinates=None, 
                          wsi_thumbnail=None, title="WSI Attention"):
        """
        Visualize WSI attention weights
        Args:
            attention_weights: Attention weights for patches [num_patches]
            patch_coordinates: Coordinates of patches [(x, y), ...]
            wsi_thumbnail: WSI thumbnail for background
        """
        if isinstance(attention_weights, torch.Tensor):
            attention_weights = attention_weights.cpu().numpy()
        
        fig, axes = plt.subplots(1, 2, figsize=self.figsize)
        
        # Attention histogram
        axes[0].hist(attention_weights, bins=50, alpha=0.7, color='blue')
        axes[0].set_xlabel('Attention Weight')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Attention Weight Distribution')
        axes[0].grid(True, alpha=0.3)
        
        # Spatial attention map
        if patch_coordinates is not None:
            x_coords = [coord[0] for coord in patch_coordinates]
            y_coords = [coord[1] for coord in patch_coordinates]
            
            # Show WSI thumbnail as background
            if wsi_thumbnail is not None:
                if isinstance(wsi_thumbnail, torch.Tensor):
                    wsi_thumbnail = wsi_thumbnail.cpu().numpy()
                axes[1].imshow(wsi_thumbnail, alpha=0.5)
            
            # Scatter plot with attention weights as colors
            scatter = axes[1].scatter(x_coords, y_coords, c=attention_weights, 
                                    cmap='hot', s=20, alpha=0.8)
            plt.colorbar(scatter, ax=axes[1], label='Attention Weight')
            axes[1].set_title('Spatial Attention Distribution')
            axes[1].set_xlabel('X Coordinate')
            axes[1].set_ylabel('Y Coordinate')
        else:
            # Just show attention as bars
            axes[1].bar(range(len(attention_weights)), 
                       sorted(attention_weights, reverse=True))
            axes[1].set_xlabel('Patch Index (sorted)')
            axes[1].set_ylabel('Attention Weight')
            axes[1].set_title('Top Attention Weights')
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        
        return fig
    
    def plot_cross_modal_attention(self, attention_matrix, 
                                 modality_names=['Imaging', 'WSI', 'Genomics', 'Lab'],
                                 title="Cross-Modal Attention"):
        """
        Visualize cross-modal attention matrix
        Args:
            attention_matrix: Attention matrix [num_modalities, num_modalities]
            modality_names: Names of modalities
        """
        if isinstance(attention_matrix, torch.Tensor):
            attention_matrix = attention_matrix.cpu().numpy()
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Create heatmap
        im = ax.imshow(attention_matrix, cmap='Blues', aspect='auto')
        
        # Set ticks and labels
        ax.set_xticks(range(len(modality_names)))
        ax.set_yticks(range(len(modality_names)))
        ax.set_xticklabels(modality_names)
        ax.set_yticklabels(modality_names)
        
        # Rotate x labels
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        
        # Add text annotations
        for i in range(len(modality_names)):
            for j in range(len(modality_names)):
                text = ax.text(j, i, f'{attention_matrix[i, j]:.3f}',
                             ha="center", va="center", color="black")
        
        # Add colorbar
        plt.colorbar(im, ax=ax, label='Attention Weight')
        
        ax.set_title(title)
        ax.set_xlabel('Key Modality')
        ax.set_ylabel('Query Modality')
        
        plt.tight_layout()
        
        return fig


class GenomicPathwayVisualizer:
    """Visualize genomic pathway networks and gene importance"""
    
    def __init__(self, figsize=(12, 8)):
        self.figsize = figsize
        
    def plot_pathway_network(self, adjacency_matrix, gene_names=None, 
                           gene_importance=None, top_k=50, 
                           title="Pathway Network"):
        """
        Visualize pathway network with gene importance
        Args:
            adjacency_matrix: Gene adjacency matrix [num_genes, num_genes]
            gene_names: List of gene names
            gene_importance: Importance scores for genes
            top_k: Number of top genes to show
        """
        if isinstance(adjacency_matrix, torch.Tensor):
            adjacency_matrix = adjacency_matrix.cpu().numpy()
        
        if gene_importance is not None and isinstance(gene_importance, torch.Tensor):
            gene_importance = gene_importance.cpu().numpy()
        
        # Select top-k genes if importance provided
        if gene_importance is not None:
            top_indices = np.argsort(gene_importance)[-top_k:]
            adj_subset = adjacency_matrix[np.ix_(top_indices, top_indices)]
            
            if gene_names is not None:
                gene_names_subset = [gene_names[i] for i in top_indices]
            else:
                gene_names_subset = [f'Gene_{i}' for i in top_indices]
            
            importance_subset = gene_importance[top_indices]
        else:
            # Random subset if no importance
            indices = np.random.choice(len(adjacency_matrix), top_k, replace=False)
            adj_subset = adjacency_matrix[np.ix_(indices, indices)]
            
            if gene_names is not None:
                gene_names_subset = [gene_names[i] for i in indices]
            else:
                gene_names_subset = [f'Gene_{i}' for i in indices]
            
            importance_subset = np.ones(top_k)
        
        # Create network graph
        G = nx.from_numpy_array(adj_subset)
        
        # Set node attributes
        for i, (node, importance) in enumerate(zip(G.nodes(), importance_subset)):
            G.nodes[node]['importance'] = importance
            G.nodes[node]['name'] = gene_names_subset[i]
        
        # Layout
        pos = nx.spring_layout(G, k=1, iterations=50)
        
        # Plot
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Draw edges
        nx.draw_networkx_edges(G, pos, alpha=0.3, width=0.5, ax=ax)
        
        # Draw nodes with size proportional to importance
        node_sizes = importance_subset * 300 + 50
        node_colors = importance_subset
        
        nodes = nx.draw_networkx_nodes(G, pos, node_size=node_sizes,
                                     node_color=node_colors, cmap='Reds',
                                     alpha=0.8, ax=ax)
        
        # Add labels for top genes
        top_gene_indices = np.argsort(importance_subset)[-10:]  # Top 10
        labels = {i: gene_names_subset[i] for i in top_gene_indices}
        nx.draw_networkx_labels(G, pos, labels, font_size=8, ax=ax)
        
        # Colorbar
        plt.colorbar(nodes, ax=ax, label='Gene Importance')
        
        ax.set_title(title)
        ax.axis('off')
        
        plt.tight_layout()
        
        return fig
    
    def plot_pathway_enrichment(self, pathway_scores, pathway_names=None,
                              top_k=20, title="Pathway Enrichment"):
        """
        Plot pathway enrichment scores
        Args:
            pathway_scores: Scores for each pathway
            pathway_names: Names of pathways
            top_k: Number of top pathways to show
        """
        if isinstance(pathway_scores, torch.Tensor):
            pathway_scores = pathway_scores.cpu().numpy()
        
        if pathway_names is None:
            pathway_names = [f'Pathway_{i}' for i in range(len(pathway_scores))]
        
        # Select top pathways
        top_indices = np.argsort(pathway_scores)[-top_k:]
        top_scores = pathway_scores[top_indices]
        top_names = [pathway_names[i] for i in top_indices]
        
        # Create horizontal bar plot
        fig, ax = plt.subplots(figsize=(10, 8))
        
        bars = ax.barh(range(len(top_names)), top_scores, 
                      color=plt.cm.viridis(np.linspace(0, 1, len(top_names))))
        
        ax.set_yticks(range(len(top_names)))
        ax.set_yticklabels(top_names)
        ax.set_xlabel('Enrichment Score')
        ax.set_title(title)
        
        # Add value labels
        for i, (bar, score) in enumerate(zip(bars, top_scores)):
            ax.text(score + 0.01 * max(top_scores), i, f'{score:.3f}',
                   va='center', ha='left')
        
        plt.tight_layout()
        
        return fig
    
    def plot_gene_expression_heatmap(self, expression_matrix, gene_names=None,
                                   sample_labels=None, cluster=True,
                                   title="Gene Expression Heatmap"):
        """
        Plot gene expression heatmap
        Args:
            expression_matrix: Expression matrix [samples, genes]
            gene_names: Gene names
            sample_labels: Sample labels
            cluster: Whether to cluster genes and samples
        """
        if isinstance(expression_matrix, torch.Tensor):
            expression_matrix = expression_matrix.cpu().numpy()
        
        # Transpose to have genes as rows
        if expression_matrix.shape[0] > expression_matrix.shape[1]:
            expression_matrix = expression_matrix.T
        
        # Select top variable genes for visualization
        gene_vars = np.var(expression_matrix, axis=1)
        top_var_indices = np.argsort(gene_vars)[-100:]  # Top 100 variable genes
        expr_subset = expression_matrix[top_var_indices]
        
        if gene_names is not None:
            gene_names_subset = [gene_names[i] for i in top_var_indices]
        else:
            gene_names_subset = [f'Gene_{i}' for i in top_var_indices]
        
        # Create DataFrame for seaborn
        df = pd.DataFrame(expr_subset, 
                         index=gene_names_subset,
                         columns=sample_labels if sample_labels else 
                                [f'Sample_{i}' for i in range(expr_subset.shape[1])])
        
        # Plot
        fig, ax = plt.subplots(figsize=(12, 10))
        
        if cluster:
            sns.clustermap(df, cmap='RdBu_r', center=0, 
                          figsize=(12, 10), cbar_kws={'label': 'Expression Level'})
            return plt.gcf()
        else:
            sns.heatmap(df, cmap='RdBu_r', center=0, ax=ax,
                       cbar_kws={'label': 'Expression Level'})
            ax.set_title(title)
            plt.tight_layout()
            return fig


class SurvivalVisualizer:
    """Visualize survival analysis results"""
    
    def __init__(self, figsize=(10, 6)):
        self.figsize = figsize
        
    def plot_kaplan_meier(self, durations, events, groups=None, group_names=None,
                         title="Kaplan-Meier Survival Curves"):
        """
        Plot Kaplan-Meier survival curves
        Args:
            durations: Survival times
            events: Event indicators (1=event, 0=censored)
            groups: Group assignments for stratification
            group_names: Names for groups
        """
        if isinstance(durations, torch.Tensor):
            durations = durations.cpu().numpy()
        if isinstance(events, torch.Tensor):
            events = events.cpu().numpy()
        if groups is not None and isinstance(groups, torch.Tensor):
            groups = groups.cpu().numpy()
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        if groups is None:
            # Single survival curve
            kmf = KaplanMeierFitter()
            kmf.fit(durations, events, label='All Patients')
            kmf.plot_survival_function(ax=ax, ci_show=True)
        else:
            # Multiple survival curves
            unique_groups = np.unique(groups)
            if group_names is None:
                group_names = [f'Group {g}' for g in unique_groups]
            
            colors = plt.cm.Set1(np.linspace(0, 1, len(unique_groups)))
            
            for i, (group, name, color) in enumerate(zip(unique_groups, group_names, colors)):
                mask = groups == group
                if np.sum(mask) > 0:
                    kmf = KaplanMeierFitter()
                    kmf.fit(durations[mask], events[mask], label=name)
                    kmf.plot_survival_function(ax=ax, ci_show=True, color=color)
        
        ax.set_xlabel('Time')
        ax.set_ylabel('Survival Probability')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        plt.tight_layout()
        
        return fig
    
    def plot_risk_stratification(self, risk_scores, durations, events,
                               n_groups=3, title="Risk Stratification"):
        """
        Plot survival curves for different risk groups
        Args:
            risk_scores: Predicted risk scores
            durations: Survival times
            events: Event indicators
            n_groups: Number of risk groups
        """
        if isinstance(risk_scores, torch.Tensor):
            risk_scores = risk_scores.cpu().numpy()
        
        # Create risk groups based on quantiles
        quantiles = np.linspace(0, 1, n_groups + 1)
        risk_groups = np.digitize(risk_scores, np.percentile(risk_scores, quantiles * 100)) - 1
        risk_groups = np.clip(risk_groups, 0, n_groups - 1)
        
        group_names = [f'Low Risk (Q{i+1})' if i == 0 
                      else f'High Risk (Q{i+1})' if i == n_groups - 1
                      else f'Medium Risk (Q{i+1})' 
                      for i in range(n_groups)]
        
        return self.plot_kaplan_meier(durations, events, risk_groups, group_names, title)
    
    def plot_concordance_evolution(self, c_indices, epochs, title="C-index Evolution"):
        """
        Plot evolution of C-index during training
        Args:
            c_indices: C-index values over time
            epochs: Corresponding epochs
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        ax.plot(epochs, c_indices, marker='o', linewidth=2, markersize=4)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('C-index')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0.5, 1.0)
        
        # Add horizontal line at 0.5 (random performance)
        ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.7, 
                  label='Random Performance')
        ax.legend()
        
        plt.tight_layout()
        
        return fig


class DecisionCurveVisualizer:
    """Visualize Decision Curve Analysis results"""
    
    def __init__(self, figsize=(10, 6)):
        self.figsize = figsize
    
    def plot_decision_curve(self, dca_results, title="Decision Curve Analysis"):
        """
        Plot decision curve analysis
        Args:
            dca_results: Results from DecisionCurveAnalysis.analyze()
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        thresholds = dca_results['thresholds']
        net_benefit = dca_results['net_benefit']
        treat_all = dca_results['treat_all']
        treat_none = dca_results['treat_none']
        
        # Plot curves
        ax.plot(thresholds, net_benefit, label='Model', linewidth=3, color='blue')
        ax.plot(thresholds, treat_all, label='Treat All', linewidth=2, 
               color='red', linestyle='--')
        ax.plot(thresholds, treat_none, label='Treat None', linewidth=2, 
               color='gray', linestyle=':')
        
        ax.set_xlabel('Threshold Probability')
        ax.set_ylabel('Net Benefit')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 1)
        
        # Highlight clinically useful range
        useful_range = net_benefit > np.maximum(treat_all, treat_none)
        if np.any(useful_range):
            useful_thresholds = thresholds[useful_range]
            ax.axvspan(useful_thresholds.min(), useful_thresholds.max(), 
                      alpha=0.2, color='green', label='Clinically Useful Range')
            ax.legend()
        
        plt.tight_layout()
        
        return fig
    
    def plot_net_benefit_comparison(self, models_dca_results, model_names,
                                  title="Net Benefit Comparison"):
        """
        Compare net benefit across multiple models
        Args:
            models_dca_results: List of DCA results for different models
            model_names: Names of the models
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        colors = plt.cm.Set1(np.linspace(0, 1, len(models_dca_results)))
        
        for i, (dca_results, name, color) in enumerate(
            zip(models_dca_results, model_names, colors)):
            
            thresholds = dca_results['thresholds']
            net_benefit = dca_results['net_benefit']
            
            ax.plot(thresholds, net_benefit, label=name, linewidth=2, color=color)
        
        # Add reference lines
        if models_dca_results:
            treat_all = models_dca_results[0]['treat_all']
            treat_none = models_dca_results[0]['treat_none']
            thresholds = models_dca_results[0]['thresholds']
            
            ax.plot(thresholds, treat_all, label='Treat All', linewidth=2, 
                   color='red', linestyle='--')
            ax.plot(thresholds, treat_none, label='Treat None', linewidth=2, 
                   color='gray', linestyle=':')
        
        ax.set_xlabel('Threshold Probability')
        ax.set_ylabel('Net Benefit')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 1)
        
        plt.tight_layout()
        
        return fig


class FeatureVisualizer:
    """Visualize learned features and embeddings"""
    
    def __init__(self, figsize=(10, 8)):
        self.figsize = figsize
    
    def plot_feature_embedding(self, features, labels=None, method='tsne',
                             title="Feature Embedding Visualization"):
        """
        Visualize high-dimensional features in 2D
        Args:
            features: High-dimensional features [n_samples, n_features]
            labels: Sample labels for coloring
            method: Dimensionality reduction method ('tsne', 'pca', 'umap')
        """
        if isinstance(features, torch.Tensor):
            features = features.cpu().numpy()
        
        # Dimensionality reduction
        if method == 'tsne':
            reducer = TSNE(n_components=2, random_state=42, perplexity=30)
            embedding = reducer.fit_transform(features)
        elif method == 'pca':
            reducer = PCA(n_components=2, random_state=42)
            embedding = reducer.fit_transform(features)
        elif method == 'umap':
            reducer = umap.UMAP(n_components=2, random_state=42)
            embedding = reducer.fit_transform(features)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Plot
        fig, ax = plt.subplots(figsize=self.figsize)
        
        if labels is not None:
            if isinstance(labels, torch.Tensor):
                labels = labels.cpu().numpy()
            
            unique_labels = np.unique(labels)
            colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
            
            for i, (label, color) in enumerate(zip(unique_labels, colors)):
                mask = labels == label
                ax.scatter(embedding[mask, 0], embedding[mask, 1], 
                          c=[color], label=f'Class {label}', alpha=0.7, s=20)
            
            ax.legend()
        else:
            ax.scatter(embedding[:, 0], embedding[:, 1], alpha=0.7, s=20)
        
        ax.set_xlabel(f'{method.upper()} 1')
        ax.set_ylabel(f'{method.upper()} 2')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        return fig
    
    def plot_modality_contribution(self, gate_values, modality_names,
                                 title="Modality Contribution"):
        """
        Plot contribution of different modalities
        Args:
            gate_values: Gate values from fusion module [n_samples, n_modalities]
            modality_names: Names of modalities
        """
        if isinstance(gate_values, torch.Tensor):
            gate_values = gate_values.cpu().numpy()
        
        # Calculate statistics
        mean_contributions = np.mean(gate_values, axis=0)
        std_contributions = np.std(gate_values, axis=0)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Bar plot of mean contributions
        bars = ax1.bar(modality_names, mean_contributions, 
                      yerr=std_contributions, capsize=5,
                      color=plt.cm.Set3(np.linspace(0, 1, len(modality_names))))
        
        ax1.set_ylabel('Mean Gate Value')
        ax1.set_title('Average Modality Contributions')
        ax1.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, mean_val in zip(bars, mean_contributions):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{mean_val:.3f}', ha='center', va='bottom')
        
        # Box plot of contribution distributions
        ax2.boxplot([gate_values[:, i] for i in range(len(modality_names))],
                   labels=modality_names)
        ax2.set_ylabel('Gate Value')
        ax2.set_title('Modality Contribution Distributions')
        ax2.set_ylim(0, 1)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        return fig


# Comprehensive visualization dashboard
class UroFusionDashboard:
    """Comprehensive dashboard for UroFusion-X visualizations"""
    
    def __init__(self):
        self.attention_viz = AttentionVisualizer()
        self.pathway_viz = GenomicPathwayVisualizer()
        self.survival_viz = SurvivalVisualizer()
        self.dca_viz = DecisionCurveVisualizer()
        self.feature_viz = FeatureVisualizer()
    
    def create_comprehensive_report(self, model_outputs, save_dir="visualizations/"):
        """
        Create comprehensive visualization report
        Args:
            model_outputs: Dictionary containing all model outputs and data
            save_dir: Directory to save visualizations
        """
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        figures = {}
        
        # Attention visualizations
        if 'attention_maps' in model_outputs:
            if 'imaging_attention' in model_outputs['attention_maps']:
                fig = self.attention_viz.plot_imaging_attention(
                    model_outputs['attention_maps']['imaging_attention'])
                figures['imaging_attention'] = fig
                fig.savefig(os.path.join(save_dir, 'imaging_attention.png'), 
                           dpi=300, bbox_inches='tight')
            
            if 'wsi_attention' in model_outputs['attention_maps']:
                fig = self.attention_viz.plot_wsi_attention(
                    model_outputs['attention_maps']['wsi_attention'])
                figures['wsi_attention'] = fig
                fig.savefig(os.path.join(save_dir, 'wsi_attention.png'), 
                           dpi=300, bbox_inches='tight')
        
        # Genomic pathway visualizations
        if 'genomic_data' in model_outputs:
            fig = self.pathway_viz.plot_pathway_network(
                model_outputs['genomic_data']['adjacency_matrix'],
                model_outputs['genomic_data'].get('gene_names'),
                model_outputs['genomic_data'].get('gene_importance'))
            figures['pathway_network'] = fig
            fig.savefig(os.path.join(save_dir, 'pathway_network.png'), 
                       dpi=300, bbox_inches='tight')
        
        # Survival analysis
        if 'survival_data' in model_outputs:
            fig = self.survival_viz.plot_kaplan_meier(
                model_outputs['survival_data']['durations'],
                model_outputs['survival_data']['events'],
                model_outputs['survival_data'].get('risk_groups'))
            figures['kaplan_meier'] = fig
            fig.savefig(os.path.join(save_dir, 'kaplan_meier.png'), 
                       dpi=300, bbox_inches='tight')
        
        # Decision curve analysis
        if 'dca_results' in model_outputs:
            fig = self.dca_viz.plot_decision_curve(model_outputs['dca_results'])
            figures['decision_curve'] = fig
            fig.savefig(os.path.join(save_dir, 'decision_curve.png'), 
                       dpi=300, bbox_inches='tight')
        
        # Feature embeddings
        if 'features' in model_outputs:
            fig = self.feature_viz.plot_feature_embedding(
                model_outputs['features']['embeddings'],
                model_outputs['features'].get('labels'))
            figures['feature_embedding'] = fig
            fig.savefig(os.path.join(save_dir, 'feature_embedding.png'), 
                       dpi=300, bbox_inches='tight')
        
        print(f"Visualization report saved to {save_dir}")
        return figures


# Example usage and testing
if __name__ == "__main__":
    print("Testing UroFusion-X visualizers...")
    
    # Create dummy data for testing
    np.random.seed(42)
    
    # Test attention visualizer
    print("Testing Attention Visualizer...")
    attention_viz = AttentionVisualizer()
    
    # Dummy 3D attention map
    attention_3d = np.random.rand(64, 64, 32)
    fig1 = attention_viz.plot_imaging_attention(attention_3d)
    plt.close(fig1)
    
    # Dummy WSI attention
    wsi_attention = np.random.beta(2, 5, 100)  # Skewed attention
    fig2 = attention_viz.plot_wsi_attention(wsi_attention)
    plt.close(fig2)
    
    print("Attention visualizer tested successfully!")
    
    # Test pathway visualizer
    print("Testing Pathway Visualizer...")
    pathway_viz = GenomicPathwayVisualizer()
    
    # Dummy adjacency matrix
    adj_matrix = np.random.choice([0, 1], size=(100, 100), p=[0.9, 0.1])
    adj_matrix = (adj_matrix + adj_matrix.T) > 0  # Make symmetric
    gene_importance = np.random.exponential(1, 100)
    
    fig3 = pathway_viz.plot_pathway_network(adj_matrix, gene_importance=gene_importance)
    plt.close(fig3)
    
    print("Pathway visualizer tested successfully!")
    
    # Test survival visualizer
    print("Testing Survival Visualizer...")
    survival_viz = SurvivalVisualizer()
    
    # Dummy survival data
    durations = np.random.exponential(50, 200)
    events = np.random.choice([0, 1], 200, p=[0.3, 0.7])
    risk_scores = np.random.randn(200)
    
    fig4 = survival_viz.plot_risk_stratification(risk_scores, durations, events)
    plt.close(fig4)
    
    print("Survival visualizer tested successfully!")
    
    # Test DCA visualizer
    print("Testing DCA Visualizer...")
    dca_viz = DecisionCurveVisualizer()
    
    # Dummy DCA results
    thresholds = np.linspace(0.01, 0.99, 100)
    net_benefit = np.random.beta(2, 3, 100) * 0.3
    treat_all = np.maximum(0, 0.3 - thresholds / (1 - thresholds) * 0.7)
    treat_none = np.zeros_like(thresholds)
    
    dca_results = {
        'thresholds': thresholds,
        'net_benefit': net_benefit,
        'treat_all': treat_all,
        'treat_none': treat_none
    }
    
    fig5 = dca_viz.plot_decision_curve(dca_results)
    plt.close(fig5)
    
    print("DCA visualizer tested successfully!")
    
    # Test feature visualizer
    print("Testing Feature Visualizer...")
    feature_viz = FeatureVisualizer()
    
    # Dummy high-dimensional features
    features = np.random.randn(200, 512)
    labels = np.random.choice([0, 1, 2], 200)
    
    fig6 = feature_viz.plot_feature_embedding(features, labels, method='pca')
    plt.close(fig6)
    
    print("Feature visualizer tested successfully!")
    
    print("\nAll visualizers tested successfully!")
    print("Available visualizations:")
    print("- 3D imaging attention maps")
    print("- WSI patch attention weights")
    print("- Cross-modal attention matrices")
    print("- Genomic pathway networks")
    print("- Gene expression heatmaps")
    print("- Kaplan-Meier survival curves")
    print("- Risk stratification plots")
    print("- Decision curve analysis")
    print("- Feature embeddings (t-SNE, PCA, UMAP)")
    print("- Modality contribution analysis")
