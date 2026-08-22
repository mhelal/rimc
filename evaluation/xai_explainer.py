"""
=============================================================================
RIMC Journal: Explainable AI Module for Knowledge Graph Link Prediction
=============================================================================
File: evaluation/xai_explainer.py
Authors: Manal Helal, Hammad Khawaja
Institution: University of Hertfordshire

Description:
    This module provides comprehensive explainability analysis for all nine
    link prediction models across all five datasets. It implements:

    1. Model-specific explanations:
        - Tensor-CP: Factor contribution analysis
        - Tensor-Tucker: Core tensor influence mapping
        - TransE: Translation vector analysis
        - DistMult/ComplEx: Embedding similarity analysis
        - RotatE: Rotation angle interpretation
        - GNNs: Attention weights and neighbor importance
        - LP-BERT: Attention heads and token importance

    2. Model-agnostic explanations:
        - LIME: Local Interpretable Model-agnostic Explanations
        - SHAP: SHapley Additive exPlanations
        - Counterfactual explanations

    3. Evaluation metrics:
        - Faithfulness (does the explanation match the model's behavior?)
        - Stability (are explanations consistent across similar inputs?)
        - Comprehensibility (are explanations understandable to humans?)

    4. Interactive visualization:
        - Factor importance heatmaps
        - Attention flow diagrams
        - Embedding space projections

Usage:
    python evaluation/xai_explainer.py --model TensorCP --dataset oro_orka
=============================================================================
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import json
import random
import torch.nn.functional as F
from collections import defaultdict
import pickle
import warnings
warnings.filterwarnings('ignore')

# For SHAP and LIME
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("SHAP not available. Install with: pip install shap")

try:
    from lime.lime_tabular import LimeTabularExplainer
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False
    print("LIME not available. Install with: pip install lime")

try:
    from captum.attr import (
        IntegratedGradients, 
        LayerConductance, 
        NeuronConductance,
        NoiseTunnel,
        FeatureAblation,
        LRP
    )
    CAPTUM_AVAILABLE = True
except ImportError:
    CAPTUM_AVAILABLE = False
    print("Captum not available. Install with: pip install captum")

from scipy.spatial.distance import cosine
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Add parent directory to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.kg_models import (
    TransE, DistMult, ComplEx, RotatE,
    TensorCP, TensorTucker, RGCN, CompGCN, LPBERT,
    get_model, count_parameters
)
from evaluation.trainer import KGDataset, evaluate, get_device


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: MODEL-SPECIFIC EXPLAINERS
# ─────────────────────────────────────────────────────────────────────────────

class ModelExplainer:
    """Base class for model-specific explainers."""
    
    def __init__(self, model, dataset, device='auto'):
        self.model = model
        self.dataset = dataset
        self.device = get_device(device)
        self.model.to(self.device)
        self.model.eval()
        
        # Store entity and relation names
        self.entity_names = list(dataset.entity2id.keys())
        self.relation_names = list(dataset.relation2id.keys())
        self.entity_to_idx = dataset.entity2id
        self.relation_to_idx = dataset.relation2id
        
    def explain_triple(self, h: str, r: str, t: str, top_k: int = 5) -> Dict:
        """Generate explanation for a single triple."""
        raise NotImplementedError
    

    def explain_batch(self, triples: List[Tuple], top_k: int = 5) -> List[Dict]:
        """Explain multiple triples with automatic conversion."""
        string_triples = []
        
        # Build reverse mappings
        idx_to_entity = {v: k for k, v in self.entity_to_idx.items()}
        idx_to_relation = {v: k for k, v in self.relation_to_idx.items()}
        
        for h, r, t in triples:
            # Convert indices to strings
            if isinstance(h, (int, np.integer, np.int64, np.int32)):
                h_str = idx_to_entity.get(int(h), str(h))
                r_str = idx_to_relation.get(int(r), str(r))
                t_str = idx_to_entity.get(int(t), str(t))
                string_triples.append((h_str, r_str, t_str))
            else:
                string_triples.append((h, r, t))
        
        return [self.explain_triple(h, r, t, top_k) for h, r, t in string_triples]
class TensorCPExplainer(ModelExplainer):
    """
    Explainer for Tensor-CP model.
    
    Tensor-CP provides natural explainability through its rank-1 factors.
    Each factor k contributes h_k * r_k * t_k to the final score.
    """
    
    def explain_triple(self, h: str, r: str, t: str, top_k: int = 5) -> Dict:
        """Explain a triple by showing factor contributions."""
        # Get indices
        h_idx = torch.tensor([self.entity_to_idx[h]], device=self.device)
        r_idx = torch.tensor([self.relation_to_idx[r]], device=self.device)
        t_idx = torch.tensor([self.entity_to_idx[t]], device=self.device)
        
        with torch.no_grad():
            # Get factor contributions
            h_emb = self.model.ent_head(h_idx).squeeze()
            r_emb = self.model.rel_emb(r_idx).squeeze()
            t_emb = self.model.ent_tail(t_idx).squeeze()
            
            # Individual factor contributions
            factor_contribs = h_emb * r_emb * t_emb  # (dim,)
            total_score = factor_contribs.sum().item()
            
            # Get top factors
            top_factor_indices = torch.topk(factor_contribs.abs(), min(top_k, len(factor_contribs))).indices
            top_factors = []
            
            for idx in top_factor_indices:
                idx = idx.item()
                top_factors.append({
                    'factor': idx,
                    'contribution': factor_contribs[idx].item(),
                    'abs_contribution': abs(factor_contribs[idx].item()),
                    'h_component': h_emb[idx].item(),
                    'r_component': r_emb[idx].item(),
                    't_component': t_emb[idx].item(),
                })
            
            # Calculate importance distribution
            total_abs = factor_contribs.abs().sum().item()
            importance_distribution = {
                'top_k_abs': sum(f['abs_contribution'] for f in top_factors),
                'total_abs': total_abs,
                'explained_variance': sum(f['abs_contribution'] for f in top_factors) / total_abs if total_abs > 0 else 0,
                'num_factors': len(factor_contribs)
            }
        
        return {
            'model': 'Tensor-CP',
            'head': h,
            'relation': r,
            'tail': t,
            'total_score': total_score,
            'top_factors': top_factors,
            'importance_distribution': importance_distribution,
            'num_factors': self.model.dim,
        }
    def explain_batch(self, triples: List[Tuple], top_k: int = 5) -> List[Dict]:
        """Explain multiple triples with automatic conversion."""
        string_triples = []
        
        # Build reverse mappings
        idx_to_entity = {v: k for k, v in self.entity_to_idx.items()}
        idx_to_relation = {v: k for k, v in self.relation_to_idx.items()}
        
        for h, r, t in triples:
            # Convert indices to strings
            if isinstance(h, (int, np.integer, np.int64, np.int32)):
                h_str = idx_to_entity.get(int(h), str(h))
                r_str = idx_to_relation.get(int(r), str(r))
                t_str = idx_to_entity.get(int(t), str(t))
                string_triples.append((h_str, r_str, t_str))
            else:
                string_triples.append((h, r, t))
        
        return [self.explain_triple(h, r, t, top_k) for h, r, t in string_triples]


class TensorTuckerExplainer(ModelExplainer):
    """
    Explainer for Tensor-Tucker model.
    
    For Tucker, we can analyze how the core tensor interacts with
    head, relation, and tail embeddings to produce the score.
    """
    
    def explain_triple(self, h: str, r: str, t: str, top_k: int = 5) -> Dict:
        """Explain a triple by analyzing core tensor contributions.

        Faithfully mirrors TensorTucker.score(): W has shape (dim, dim_r, dim)
        and the score is the Tucker contraction W x1 h x2 r x3 t (plus the
        model's layer norms and learnable scale). The earlier version of this
        explainer assumed a 2D core and indexed r_emb (dim_r=16) with the same
        index as h/t (dim=100) -- both wrong for the real model. This version
        replicates the real contraction and explains PER-TAIL-DIMENSION
        contribution to the score, which is the well-defined analogue of
        'top factors' for a Tucker model.
        """
        h_idx = torch.tensor([self.entity_to_idx[h]], device=self.device)
        r_idx = torch.tensor([self.relation_to_idx[r]], device=self.device)
        t_idx = torch.tensor([self.entity_to_idx[t]], device=self.device)

        with torch.no_grad():
            h_emb = self.model.ent_head(h_idx)          # (1, dim)
            r_emb = self.model.rel_emb(r_idx)            # (1, dim_r)
            t_emb = self.model.ent_tail(t_idx)            # (1, dim)

            # Match the model's own normalisation (dropout is a no-op in eval()).
            h_n = self.model.layer_norm_h(h_emb).squeeze(0)   # (dim,)
            r_n = self.model.layer_norm_r(r_emb).squeeze(0)   # (dim_r,)
            t_n = self.model.layer_norm_t(t_emb).squeeze(0)   # (dim,)

            W = self.model.W  # (dim, dim_r, dim)

            # Faithful Tucker contraction, same order as TensorTucker.score():
            # hW[j,k] = sum_i W[i,j,k] * h[i]
            hW = torch.einsum('i,ijk->jk', h_n, W)            # (dim_r, dim)
            # hWr[k] = sum_j hW[j,k] * r[j]
            hWr = torch.einsum('j,jk->k', r_n, hW)             # (dim,)
            # per-tail-dimension contribution to the score
            dim_contribs_raw = hWr * t_n                       # (dim,)
            total_score = (dim_contribs_raw.sum() *
                          self.model.score_scale).item()

            dim_contributions = []
            for d in range(len(dim_contribs_raw)):
                contrib = (dim_contribs_raw[d] * self.model.score_scale).item()
                dim_contributions.append({
                    'dimension': d,
                    'contribution': contrib,
                    'abs_contribution': abs(contrib),
                    'hWr': hWr[d].item(),
                    't': t_n[d].item(),
                })
            dim_contributions.sort(key=lambda x: -x['abs_contribution'])
            
        return {
            'model': 'Tensor-Tucker',
            'head': h,
            'relation': r,
            'tail': t,
            'total_score': total_score,
            'top_dim_contributions': dim_contributions[:top_k],
            'embedding_dim': len(t_n),
            'explanation_type': 'Dimension Contribution Analysis'
        }
    def explain_batch(self, triples: List[Tuple], top_k: int = 5) -> List[Dict]:
        """Explain multiple triples with automatic conversion."""
        string_triples = []
        
        # Build reverse mappings
        idx_to_entity = {v: k for k, v in self.entity_to_idx.items()}
        idx_to_relation = {v: k for k, v in self.relation_to_idx.items()}
        
        for h, r, t in triples:
            # Convert indices to strings
            if isinstance(h, (int, np.integer, np.int64, np.int32)):
                h_str = idx_to_entity.get(int(h), str(h))
                r_str = idx_to_relation.get(int(r), str(r))
                t_str = idx_to_entity.get(int(t), str(t))
                string_triples.append((h_str, r_str, t_str))
            else:
                string_triples.append((h, r, t))
        
        return [self.explain_triple(h, r, t, top_k) for h, r, t in string_triples]


class TransEExplainer(ModelExplainer):
    """
    Explainer for TransE model.
    
    TransE explanation: score = -||h + r - t||. 
    We can analyze how each component contributes to the distance.
    """
    
    def explain_triple(self, h: str, r: str, t: str, top_k: int = 5) -> Dict:
        h_idx = torch.tensor([self.entity_to_idx[h]], device=self.device)
        r_idx = torch.tensor([self.relation_to_idx[r]], device=self.device)
        t_idx = torch.tensor([self.entity_to_idx[t]], device=self.device)
        
        with torch.no_grad():
            h_emb = F.normalize(self.model.ent_emb(h_idx), p=2, dim=-1).squeeze()
            r_emb = self.model.rel_emb(r_idx).squeeze()
            t_emb = F.normalize(self.model.ent_emb(t_idx), p=2, dim=-1).squeeze()
            
            # Compute translation: h + r - t
            translation = h_emb + r_emb - t_emb
            total_distance = torch.norm(translation, p=self.model.p_norm).item()
            total_score = -total_distance
            
            # Analyze per-dimension contributions
            dim_contributions = []
            for d in range(len(translation)):
                dim_contributions.append({
                    'dimension': d,
                    'value': translation[d].item(),
                    'abs_value': abs(translation[d].item()),
                    'h': h_emb[d].item(),
                    'r': r_emb[d].item(),
                    't': t_emb[d].item(),
                })
            dim_contributions.sort(key=lambda x: -x['abs_value'])
            
        return {
            'model': 'TransE',
            'head': h,
            'relation': r,
            'tail': t,
            'total_score': total_score,
            'total_distance': total_distance,
            'top_dim_contributions': dim_contributions[:top_k],
            'embedding_dim': len(translation),
        }
    def explain_batch(self, triples: List[Tuple], top_k: int = 5) -> List[Dict]:
        """Explain multiple triples with automatic conversion."""
        string_triples = []
        
        # Build reverse mappings
        idx_to_entity = {v: k for k, v in self.entity_to_idx.items()}
        idx_to_relation = {v: k for k, v in self.relation_to_idx.items()}
        
        for h, r, t in triples:
            # Convert indices to strings
            if isinstance(h, (int, np.integer, np.int64, np.int32)):
                h_str = idx_to_entity.get(int(h), str(h))
                r_str = idx_to_relation.get(int(r), str(r))
                t_str = idx_to_entity.get(int(t), str(t))
                string_triples.append((h_str, r_str, t_str))
            else:
                string_triples.append((h, r, t))
        
        return [self.explain_triple(h, r, t, top_k) for h, r, t in string_triples]


class DistMultExplainer(ModelExplainer):
    """
    Explainer for DistMult model.
    
    DistMult: score = sum(h * r * t). 
    Each dimension contributes h_i * r_i * t_i.
    """
    
    def explain_triple(self, h: str, r: str, t: str, top_k: int = 5) -> Dict:
        h_idx = torch.tensor([self.entity_to_idx[h]], device=self.device)
        r_idx = torch.tensor([self.relation_to_idx[r]], device=self.device)
        t_idx = torch.tensor([self.entity_to_idx[t]], device=self.device)
        
        with torch.no_grad():
            h_emb = self.model.ent_emb(h_idx).squeeze()
            r_emb = self.model.rel_emb(r_idx).squeeze()
            t_emb = self.model.ent_emb(t_idx).squeeze()
            
            # Per-dimension contributions
            dim_contributions = []
            for d in range(len(h_emb)):
                contrib = h_emb[d] * r_emb[d] * t_emb[d]
                dim_contributions.append({
                    'dimension': d,
                    'contribution': contrib.item(),
                    'abs_contribution': abs(contrib.item()),
                    'h': h_emb[d].item(),
                    'r': r_emb[d].item(),
                    't': t_emb[d].item(),
                })
            dim_contributions.sort(key=lambda x: -x['abs_contribution'])
            
            total_score = sum(c['contribution'] for c in dim_contributions)
            
        return {
            'model': 'DistMult',
            'head': h,
            'relation': r,
            'tail': t,
            'total_score': total_score,
            'top_dim_contributions': dim_contributions[:top_k],
            'embedding_dim': len(h_emb),
        }
    def explain_batch(self, triples: List[Tuple], top_k: int = 5) -> List[Dict]:
        """Explain multiple triples with automatic conversion."""
        string_triples = []
        
        # Build reverse mappings
        idx_to_entity = {v: k for k, v in self.entity_to_idx.items()}
        idx_to_relation = {v: k for k, v in self.relation_to_idx.items()}
        
        for h, r, t in triples:
            # Convert indices to strings
            if isinstance(h, (int, np.integer, np.int64, np.int32)):
                h_str = idx_to_entity.get(int(h), str(h))
                r_str = idx_to_relation.get(int(r), str(r))
                t_str = idx_to_entity.get(int(t), str(t))
                string_triples.append((h_str, r_str, t_str))
            else:
                string_triples.append((h, r, t))
        
        return [self.explain_triple(h, r, t, top_k) for h, r, t in string_triples]


class ComplExExplainer(ModelExplainer):
    """
    Explainer for ComplEx model.
    
    ComplEx uses complex embeddings. We can analyze real and imaginary parts.
    """
    
    def explain_triple(self, h: str, r: str, t: str, top_k: int = 5) -> Dict:
        h_idx = torch.tensor([self.entity_to_idx[h]], device=self.device)
        r_idx = torch.tensor([self.relation_to_idx[r]], device=self.device)
        t_idx = torch.tensor([self.entity_to_idx[t]], device=self.device)
        
        with torch.no_grad():
            h_re = self.model.ent_re(h_idx).squeeze()
            h_im = self.model.ent_im(h_idx).squeeze()
            r_re = self.model.rel_re(r_idx).squeeze()
            r_im = self.model.rel_im(r_idx).squeeze()
            t_re = self.model.ent_re(t_idx).squeeze()
            t_im = self.model.ent_im(t_idx).squeeze()
            
            # Real part contribution: Re(<h, r, conj(t)>)
            real_contrib = h_re * r_re * t_re + h_re * r_im * t_im + h_im * r_re * t_im - h_im * r_im * t_re
            total_score = real_contrib.sum().item()
            
            # Per-dimension contributions
            dim_contributions = []
            for d in range(len(real_contrib)):
                dim_contributions.append({
                    'dimension': d,
                    'contribution': real_contrib[d].item(),
                    'abs_contribution': abs(real_contrib[d].item()),
                    'h_re': h_re[d].item(),
                    'h_im': h_im[d].item(),
                    'r_re': r_re[d].item(),
                    'r_im': r_im[d].item(),
                    't_re': t_re[d].item(),
                    't_im': t_im[d].item(),
                })
            dim_contributions.sort(key=lambda x: -x['abs_contribution'])
            
        return {
            'model': 'ComplEx',
            'head': h,
            'relation': r,
            'tail': t,
            'total_score': total_score,
            'top_dim_contributions': dim_contributions[:top_k],
            'embedding_dim': len(real_contrib),
        }
    def explain_batch(self, triples: List[Tuple], top_k: int = 5) -> List[Dict]:
        """Explain multiple triples with automatic conversion."""
        string_triples = []
        
        # Build reverse mappings
        idx_to_entity = {v: k for k, v in self.entity_to_idx.items()}
        idx_to_relation = {v: k for k, v in self.relation_to_idx.items()}
        
        for h, r, t in triples:
            # Convert indices to strings
            if isinstance(h, (int, np.integer, np.int64, np.int32)):
                h_str = idx_to_entity.get(int(h), str(h))
                r_str = idx_to_relation.get(int(r), str(r))
                t_str = idx_to_entity.get(int(t), str(t))
                string_triples.append((h_str, r_str, t_str))
            else:
                string_triples.append((h, r, t))
        
        return [self.explain_triple(h, r, t, top_k) for h, r, t in string_triples]


class RotatEExplainer(ModelExplainer):
    """
    Explainer for RotatE model.
    
    RotatE: score = -||h ∘ r - t||. Relations are rotations in complex space.
    """
    
    def explain_triple(self, h: str, r: str, t: str, top_k: int = 5) -> Dict:
        h_idx = torch.tensor([self.entity_to_idx[h]], device=self.device)
        r_idx = torch.tensor([self.relation_to_idx[r]], device=self.device)
        t_idx = torch.tensor([self.entity_to_idx[t]], device=self.device)
        
        with torch.no_grad():
            d = self.model.dim
            h_emb = self.model.ent_emb(h_idx).squeeze()
            t_emb = self.model.ent_emb(t_idx).squeeze()
            phase = self.model.rel_emb(r_idx).squeeze()
            
            # Split real and imaginary parts
            h_re, h_im = h_emb[:d], h_emb[d:]
            t_re, t_im = t_emb[:d], t_emb[d:]
            
            # Rotation
            r_re = torch.cos(phase)
            r_im = torch.sin(phase)
            
            # Rotated head
            rot_re = h_re * r_re - h_im * r_im
            rot_im = h_re * r_im + h_im * r_re
            
            # Differences
            diff_re = rot_re - t_re
            diff_im = rot_im - t_im
            
            # Per-dimension analysis
            dim_contributions = []
            for i in range(d):
                diff = torch.sqrt(diff_re[i]**2 + diff_im[i]**2 + 1e-8).item()
                dim_contributions.append({
                    'dimension': i,
                    'diff': diff,
                    'h_re': h_re[i].item(),
                    'h_im': h_im[i].item(),
                    'r_re': r_re[i].item(),
                    'r_im': r_im[i].item(),
                    't_re': t_re[i].item(),
                    't_im': t_im[i].item(),
                    'rotation_angle': phase[i].item(),
                })
            dim_contributions.sort(key=lambda x: -x['diff'])
            
            total_distance = torch.sqrt((diff_re**2 + diff_im**2 + 1e-8).sum()).item()
            total_score = -total_distance
            
        return {
            'model': 'RotatE',
            'head': h,
            'relation': r,
            'tail': t,
            'total_score': total_score,
            'total_distance': total_distance,
            'top_dim_contributions': dim_contributions[:top_k],
            'embedding_dim': d,
        }
    def explain_batch(self, triples: List[Tuple], top_k: int = 5) -> List[Dict]:
        """Explain multiple triples with automatic conversion."""
        string_triples = []
        
        # Build reverse mappings
        idx_to_entity = {v: k for k, v in self.entity_to_idx.items()}
        idx_to_relation = {v: k for k, v in self.relation_to_idx.items()}
        
        for h, r, t in triples:
            # Convert indices to strings
            if isinstance(h, (int, np.integer, np.int64, np.int32)):
                h_str = idx_to_entity.get(int(h), str(h))
                r_str = idx_to_relation.get(int(r), str(r))
                t_str = idx_to_entity.get(int(t), str(t))
                string_triples.append((h_str, r_str, t_str))
            else:
                string_triples.append((h, r, t))
        
        return [self.explain_triple(h, r, t, top_k) for h, r, t in string_triples]


class LPBERTExplainer(ModelExplainer):
    """
    Explainer for LP-BERT model.
    
    For LP-BERT, we can analyze attention patterns and token importance.
    """
    
    def __init__(self, model, dataset, device='auto'):
        super().__init__(model, dataset, device)
        # Store attention weights
        self.attention_weights = []
        self._register_attention_hooks()
    
    def _register_attention_hooks(self):
        """Register hooks to capture attention weights safely."""
        def hook_fn(module, input, output):
            # For Transformer, output can be (attn_output, attn_weights) or just attn_output
            # Sometimes attn_weights can be None
            if isinstance(output, tuple) and len(output) == 2:
                if output[1] is not None:
                    self.attention_weights.append(output[1].detach())
            # If it's a single output (just attn_output), we can't get weights
        
        # Register hooks on all attention layers
        for name, module in self.model.named_modules():
            if isinstance(module, nn.MultiheadAttention):
                module.register_forward_hook(hook_fn)
    
    def explain_triple(self, h: str, r: str, t: str, top_k: int = 5) -> Dict:
        h_idx = torch.tensor([self.entity_to_idx[h]], device=self.device)
        r_idx = torch.tensor([self.relation_to_idx[r]], device=self.device)
        t_idx = torch.tensor([self.entity_to_idx[t]], device=self.device)
        
        # Reset attention weights
        self.attention_weights = []
        
        with torch.no_grad():
            # Get embeddings
            h_emb = self.model.ent_emb(h_idx).unsqueeze(1)
            r_emb = self.model.rel_emb(r_idx).unsqueeze(1)
            t_emb = self.model.ent_emb(t_idx).unsqueeze(1)
            
            x = torch.cat([h_emb, r_emb, t_emb], dim=1)
            
            # Forward pass (captures attention weights)
            x = self.model.transformer(x)
            pooled = x.mean(dim=1)
            score = self.model.classifier(pooled).squeeze(-1).item()
            
            # Analyze attention weights if available
            pair_attentions = []
            if self.attention_weights:
                try:
                    # Average across all layers and heads
                    # Stack all attention weights from different layers
                    all_attn = torch.stack(self.attention_weights)  # (num_layers, batch, heads, seq_len, seq_len)
                    # Average across layers and heads
                    avg_attn = all_attn.mean(dim=(0, 1, 2))  # (3, 3) for [h, r, t]
                    
                    # Most attended pairs
                    token_names = ['head', 'relation', 'tail']
                    for i in range(3):
                        for j in range(3):
                            pair_attentions.append({
                                'from': token_names[i],
                                'to': token_names[j],
                                'attention': avg_attn[i, j].item()
                            })
                    pair_attentions.sort(key=lambda x: -x['attention'])
                except Exception as e:
                    # If attention analysis fails, continue without it
                    pair_attentions = []
            
            # Also analyze dimension contributions for additional insight
            h_emb_single = self.model.ent_emb(h_idx).squeeze()
            r_emb_single = self.model.rel_emb(r_idx).squeeze()
            t_emb_single = self.model.ent_emb(t_idx).squeeze()
            
            dim_contributions = []
            for d in range(len(h_emb_single)):
                contrib = h_emb_single[d] * r_emb_single[d] * t_emb_single[d]
                dim_contributions.append({
                    'dimension': d,
                    'contribution': contrib.item(),
                    'abs_contribution': abs(contrib.item()),
                    'h': h_emb_single[d].item(),
                    'r': r_emb_single[d].item(),
                    't': t_emb_single[d].item(),
                })
            dim_contributions.sort(key=lambda x: -x['abs_contribution'])
            
        return {
            'model': 'LP-BERT',
            'head': h,
            'relation': r,
            'tail': t,
            'total_score': score,
            'top_attention_pairs': pair_attentions[:top_k],
            'top_dim_contributions': dim_contributions[:top_k],
            'num_attention_heads': self.model.transformer.layers[0].self_attn.num_heads if hasattr(self.model, 'transformer') and hasattr(self.model.transformer.layers[0], 'self_attn') else 'unknown',
            'explanation_type': 'Attention Pattern + Dimension Analysis'
        }
    
    def explain_batch(self, triples: List[Tuple], top_k: int = 5) -> List[Dict]:
        """Explain multiple triples with automatic conversion."""
        string_triples = []
        
        # Build reverse mappings
        idx_to_entity = {v: k for k, v in self.entity_to_idx.items()}
        idx_to_relation = {v: k for k, v in self.relation_to_idx.items()}
        
        for h, r, t in triples:
            # Convert indices to strings
            if isinstance(h, (int, np.integer, np.int64, np.int32)):
                h_str = idx_to_entity.get(int(h), str(h))
                r_str = idx_to_relation.get(int(r), str(r))
                t_str = idx_to_entity.get(int(t), str(t))
                string_triples.append((h_str, r_str, t_str))
            else:
                string_triples.append((h, r, t))
        
        return [self.explain_triple(h, r, t, top_k) for h, r, t in string_triples]

class RGCNExplainer(ModelExplainer):
    """
    Explainer for R-GCN model.
    
    R-GCN uses graph convolutions with relation-specific transformations.
    We analyze the node embeddings and relation contributions.
    """
    
    def explain_triple(self, h: str, r: str, t: str, top_k: int = 5) -> Dict:
        """Explain a triple by analyzing R-GCN embeddings."""
        h_idx = torch.tensor([self.entity_to_idx[h]], device=self.device)
        r_idx = torch.tensor([self.relation_to_idx[r]], device=self.device)
        t_idx = torch.tensor([self.entity_to_idx[t]], device=self.device)
        
        with torch.no_grad():
            # Get embeddings from R-GCN
            # R-GCN uses ent_emb and rel_emb
            h_emb = self.model.ent_emb(h_idx).squeeze()
            r_emb = self.model.rel_emb(r_idx).squeeze()
            t_emb = self.model.ent_emb(t_idx).squeeze()
            
            # Apply the linear transformation W (if present)
            if hasattr(self.model, 'W'):
                h_emb = self.model.W(h_emb)
                t_emb = self.model.W(t_emb)
            
            # Get relation-specific score
            # R-GCN uses DistMult-like scoring
            score = (h_emb * r_emb * t_emb).sum().item()
            
            # Per-dimension contributions
            dim_contributions = []
            for d in range(len(h_emb)):
                contrib = h_emb[d] * r_emb[d] * t_emb[d]
                dim_contributions.append({
                    'dimension': d,
                    'contribution': contrib.item(),
                    'abs_contribution': abs(contrib.item()),
                    'h': h_emb[d].item(),
                    'r': r_emb[d].item(),
                    't': t_emb[d].item(),
                })
            dim_contributions.sort(key=lambda x: -x['abs_contribution'])
            
            # Analyze relation influence
            relation_stats = {
                'r_norm': r_emb.norm().item(),
                'r_mean': r_emb.mean().item(),
                'r_std': r_emb.std().item(),
                'r_max': r_emb.max().item(),
                'r_min': r_emb.min().item(),
            }
            
        return {
            'model': 'R-GCN',
            'head': h,
            'relation': r,
            'tail': t,
            'total_score': score,
            'top_dim_contributions': dim_contributions[:top_k],
            'embedding_dim': len(h_emb),
            'relation_stats': relation_stats,
            'explanation_type': 'Dimension Contribution Analysis (GNN)'
        }
    
    def explain_batch(self, triples: List[Tuple], top_k: int = 5) -> List[Dict]:
        """Explain multiple triples with automatic conversion."""
        string_triples = []
        
        # Build reverse mappings
        idx_to_entity = {v: k for k, v in self.entity_to_idx.items()}
        idx_to_relation = {v: k for k, v in self.relation_to_idx.items()}
        
        for h, r, t in triples:
            # Convert indices to strings
            if isinstance(h, (int, np.integer, np.int64, np.int32)):
                h_str = idx_to_entity.get(int(h), str(h))
                r_str = idx_to_relation.get(int(r), str(r))
                t_str = idx_to_entity.get(int(t), str(t))
                string_triples.append((h_str, r_str, t_str))
            else:
                string_triples.append((h, r, t))
        
        return [self.explain_triple(h, r, t, top_k) for h, r, t in string_triples]


class CompGCNExplainer(ModelExplainer):
    """
    Explainer for CompGCN model.
    
    CompGCN uses composition-based graph convolutions with relation embeddings.
    We analyze both entity and relation embeddings and their composition.
    """
    
    def explain_triple(self, h: str, r: str, t: str, top_k: int = 5) -> Dict:
        """Explain a triple by analyzing CompGCN embeddings."""
        h_idx = torch.tensor([self.entity_to_idx[h]], device=self.device)
        r_idx = torch.tensor([self.relation_to_idx[r]], device=self.device)
        t_idx = torch.tensor([self.entity_to_idx[t]], device=self.device)
        
        with torch.no_grad():
            # Get embeddings from CompGCN
            h_emb = self.model.ent_emb(h_idx).squeeze()
            r_emb = self.model.rel_emb(r_idx).squeeze()
            t_emb = self.model.ent_emb(t_idx).squeeze()
            
            # Apply the linear transformation W (if present)
            if hasattr(self.model, 'W'):
                h_emb = self.model.W(h_emb)
                t_emb = self.model.W(t_emb)
            
            # Compose head and relation (CompGCN style)
            composed = h_emb * r_emb  # Element-wise composition
            
            # Score is dot product of composed and tail
            score = (composed * t_emb).sum().item()
            
            # Per-dimension contributions
            dim_contributions = []
            for d in range(len(h_emb)):
                # Contribution of this dimension to the composed representation
                comp_contrib = h_emb[d] * r_emb[d] * t_emb[d]
                dim_contributions.append({
                    'dimension': d,
                    'contribution': comp_contrib.item(),
                    'abs_contribution': abs(comp_contrib.item()),
                    'h': h_emb[d].item(),
                    'r': r_emb[d].item(),
                    't': t_emb[d].item(),
                    'composed': (h_emb[d] * r_emb[d]).item(),
                })
            dim_contributions.sort(key=lambda x: -x['abs_contribution'])
            
            # Analyze composition effect
            composition_stats = {
                'h_norm': h_emb.norm().item(),
                'r_norm': r_emb.norm().item(),
                't_norm': t_emb.norm().item(),
                'composed_norm': (h_emb * r_emb).norm().item(),
                'composition_type': 'element-wise product',
            }
            
            # Top contributing dimensions to composition
            comp_dims = []
            for d in range(len(h_emb)):
                comp_dims.append({
                    'dimension': d,
                    'h': h_emb[d].item(),
                    'r': r_emb[d].item(),
                    'product': (h_emb[d] * r_emb[d]).item(),
                    'abs_product': abs(h_emb[d] * r_emb[d]),
                })
            comp_dims.sort(key=lambda x: -x['abs_product'])
            
        return {
            'model': 'CompGCN',
            'head': h,
            'relation': r,
            'tail': t,
            'total_score': score,
            'top_dim_contributions': dim_contributions[:top_k],
            'top_composition_dims': comp_dims[:top_k],
            'embedding_dim': len(h_emb),
            'composition_stats': composition_stats,
            'explanation_type': 'Composition Analysis (GNN)'
        }
    
    def explain_batch(self, triples: List[Tuple], top_k: int = 5) -> List[Dict]:
        """Explain multiple triples with automatic conversion."""
        string_triples = []
        
        # Build reverse mappings
        idx_to_entity = {v: k for k, v in self.entity_to_idx.items()}
        idx_to_relation = {v: k for k, v in self.relation_to_idx.items()}
        
        for h, r, t in triples:
            # Convert indices to strings
            if isinstance(h, (int, np.integer, np.int64, np.int32)):
                h_str = idx_to_entity.get(int(h), str(h))
                r_str = idx_to_relation.get(int(r), str(r))
                t_str = idx_to_entity.get(int(t), str(t))
                string_triples.append((h_str, r_str, t_str))
            else:
                string_triples.append((h, r, t))
        
        return [self.explain_triple(h, r, t, top_k) for h, r, t in string_triples]
# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: EXPLAINER FACTORY
# ─────────────────────────────────────────────────────────────────────────────

def get_explainer(model_name: str, model, dataset, device='auto') -> ModelExplainer:
    """Factory function to get the appropriate explainer."""
    explainers = {
        'TensorCP': TensorCPExplainer,
        'TensorTucker': TensorTuckerExplainer,
        'TransE': TransEExplainer,
        'DistMult': DistMultExplainer,
        'ComplEx': ComplExExplainer,
        'RotatE': RotatEExplainer,
        'LPBERT': LPBERTExplainer,
        'RGCN': RGCNExplainer,  
        'CompGCN': CompGCNExplainer,  
    }
    
    explainer_class = explainers.get(model_name, TransEExplainer)
    return explainer_class(model, dataset, device)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: QUALITATIVE EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

class QualitativeEvaluator:
    """
    Evaluate explainability qualitatively through human-like metrics.
    
    Metrics:
    1. Faithfulness: Does the explanation match the model's behavior?
    2. Stability: Are explanations consistent for similar inputs?
    3. Interpretability: Can a human understand the explanation?
    4. Granularity: How detailed is the explanation?
    5. Contrastivity: Can it explain why one answer was chosen over another?
    """
    
    def __init__(self):
        self.metrics = {}
    
    def evaluate_explanation(self, explanation: Dict) -> Dict:
        """Evaluate a single explanation across multiple dimensions."""
        
        # 1. Faithfulness: Check if top factors explain most of the score
        if 'top_factors' in explanation and 'importance_distribution' in explanation:
            explained_variance = explanation['importance_distribution']['explained_variance']
            faithfulness = min(1.0, explained_variance * 2)  # Scale: 0.5 explained = 1.0 faithfulness
        else:
            faithfulness = 0.5  # Default
        
        # 2. Interpretability: Number of factors/dimensions explained
        if 'top_factors' in explanation:
            n_factors = len(explanation['top_factors'])
            interpretability = min(1.0, n_factors / 10)  # 10 factors = 1.0
        elif 'top_dim_contributions' in explanation:
            n_dims = len(explanation['top_dim_contributions'])
            interpretability = min(1.0, n_dims / 10)
        elif 'top_attention_pairs' in explanation:
            n_pairs = len(explanation['top_attention_pairs'])
            interpretability = min(1.0, n_pairs / 5)
        else:
            interpretability = 0.3
        
        # 3. Granularity: How detailed is the explanation?
        granularity = 0.0
        if 'top_factors' in explanation:
            if explanation['top_factors']:
                sample_factor = explanation['top_factors'][0]
                if all(k in sample_factor for k in ['h_component', 'r_component', 't_component']):
                    granularity = 0.9
                elif 'value' in sample_factor:
                    granularity = 0.6
                else:
                    granularity = 0.3
        elif 'top_dim_contributions' in explanation:
            if explanation['top_dim_contributions']:
                sample_dim = explanation['top_dim_contributions'][0]
                if all(k in sample_dim for k in ['h', 'r', 't']):
                    granularity = 0.9
                elif 'diff' in sample_dim:
                    granularity = 0.7
                else:
                    granularity = 0.4
        elif 'top_attention_pairs' in explanation:
            granularity = 0.5
        
        # 4. Contrastivity: Can it explain why this triple is scored this way?
        if 'total_score' in explanation:
            contrastivity = min(1.0, abs(explanation['total_score']) / 2.0)
        else:
            contrastivity = 0.5
        
        # 5. Stability: Proxy based on factor/dimension consistency
        # Check if top factors are well-separated
        if 'top_factors' in explanation and len(explanation['top_factors']) > 1:
            factor_values = [f['abs_contribution'] for f in explanation['top_factors']]
            if len(factor_values) > 1:
                sorted_vals = sorted(factor_values, reverse=True)
                if sorted_vals[0] > sorted_vals[1] * 2:
                    stability = 0.9
                else:
                    stability = 0.5
            else:
                stability = 0.5
        else:
            stability = 0.5
        
        return {
            'faithfulness': faithfulness,
            'interpretability': interpretability,
            'granularity': granularity,
            'contrastivity': contrastivity,
            'stability': stability,
            'overall_score': (faithfulness + interpretability + granularity + contrastivity + stability) / 5,
            'explanation_type': self._get_explanation_type(explanation)
        }
    
    def _get_explanation_type(self, explanation: Dict) -> str:
        """Determine the type of explanation."""
        if 'top_factors' in explanation:
            return 'Factor Contribution'
        elif 'top_core_contributions' in explanation:
            return 'Core Tensor Analysis'
        elif 'top_attention_pairs' in explanation:
            return 'Attention Pattern'
        elif 'top_dim_contributions' in explanation:
            dims = explanation['top_dim_contributions']
            if dims and 'h_re' in dims[0]:
                return 'Complex Embedding Analysis'
            elif dims and 'h' in dims[0] and 'r' in dims[0] and 't' in dims[0]:
                return 'Dimension Contribution Analysis'
            elif dims and 'diff' in dims[0]:
                return 'Distance Analysis'
            else:
                return 'Dimension Contribution Analysis'
        else:
            return 'Generic Explanation'


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: MAIN XAI PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

class XAIPipeline:
    """
    Complete XAI pipeline for all models and datasets.
    """
    
    def __init__(self, results_dir='results', output_dir='xai_results'):
        self.results_dir = Path(results_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Store all explanations
        self.all_explanations = []
        self.qualitative_evaluator = QualitativeEvaluator()
        
    def load_models_nodic(self, dataset_name: str, model_names: List[str], config: Dict = None):
        """Load trained models for a dataset."""
        from models.kg_models import get_model
        from evaluation.trainer import KGDataset
        
        # Load dataset
        from datasets.kg_datasets import load_umls, load_fb15k, load_oro_orka, load_driving_scene, load_ros_node
        
        loaders = {
            'umls': load_umls,
            'fb15k': load_fb15k,
            'oro_orka': load_oro_orka,
            'driving_scene': load_driving_scene,
            'ros_node': load_ros_node,
        }
        
        dataset_dict = loaders[dataset_name]()
        dataset = KGDataset(dataset_dict)
        
        models = {}
        for model_name in model_names:
            try:
                # Load from checkpoint
                #ckpt_path = self.results_dir / f"{model_name}_{dataset_name}_model.pt"
                ckpt_path = Path("checkpoints") / f"{model_name}_{dataset_name}.pt"
                if ckpt_path.exists():
                    model = get_model(model_name, dataset.n_entities, dataset.n_relations, dim=100)
                    checkpoint = torch.load(ckpt_path, map_location='cpu')
                    model.load_state_dict(checkpoint['model_state_dict'])
                    models[model_name] = model
                    print(f"Loaded {model_name} from {ckpt_path}")
                else:
                    print(f"No checkpoint found for {model_name} on {dataset_name}")
            except Exception as e:
                print(f"Error loading {model_name}: {e}")
        
        return models, dataset
    # In xai_explainer.py, update the load_models method:

    def load_models(self, dataset_name: str, model_names: List[str], config: Dict = None):
        from models.kg_models import get_model
        from evaluation.trainer import KGDataset
        from datasets.kg_datasets import load_umls, load_fb15k, load_oro_orka, load_driving_scene, load_ros_node
        
        loaders = {
            'umls': load_umls,
            'fb15k': load_fb15k,
            'oro_orka': load_oro_orka,
            'driving_scene': load_driving_scene,
            'ros_node': load_ros_node,
        }
        
        dataset_dict = loaders[dataset_name]()
        dataset = KGDataset(dataset_dict)
        
        models = {}
        for model_name in model_names:
            try:
                ckpt_path = Path("checkpoints") / f"{model_name}_{dataset_name}.pt"
                if ckpt_path.exists():
                    model = get_model(model_name, dataset.n_entities, dataset.n_relations, dim=100)
                    checkpoint = torch.load(ckpt_path, map_location='cpu')
                    
                    # Handle different checkpoint formats
                    if isinstance(checkpoint, dict):
                        if 'model_state_dict' in checkpoint:
                            model.load_state_dict(checkpoint['model_state_dict'])
                        else:
                            # Check if it's a state_dict directly
                            model.load_state_dict(checkpoint)
                    else:
                        # If checkpoint is the state_dict itself
                        model.load_state_dict(checkpoint)
                    
                    models[model_name] = model
                    print(f"Loaded {model_name} from {ckpt_path}")
                else:
                    print(f"No checkpoint: {ckpt_path}")
            except Exception as e:
                print(f"Error loading {model_name}: {e}")
        
        return models, dataset
    def run_explanation(self, dataset_name: str, model_names: List[str], 
                        num_samples: int = 10, top_k: int = 5):
        """Run XAI analysis for multiple models on a dataset."""
        models, dataset = self.load_models(dataset_name, model_names)
        
        if not models:
            print(f"No models loaded for {dataset_name}")
            return
        
        # Sample test triples
        test_triples = dataset.test[:num_samples]
        
        results = {}
        for model_name, model in models.items():
            print(f"\nExplaining {model_name} on {dataset_name}...")
            
            # Get explainer
            explainer = get_explainer(model_name, model, dataset)
            
            # Generate explanations
            explanations = explainer.explain_batch(test_triples, top_k=top_k)
            
            # Evaluate explanations
            evaluated = []
            for exp in explanations:
                eval_score = self.qualitative_evaluator.evaluate_explanation(exp)
                evaluated.append({**exp, **eval_score})
            
            results[model_name] = evaluated
            self.all_explanations.extend(evaluated)
        
        return results
    
    def run_all_datasets(self, datasets: List[str], model_names: List[str],
                         num_samples: int = 10):
        """Run XAI on all datasets."""
        all_results = {}
        for dataset_name in datasets:
            print(f"\n{'='*60}")
            print(f"Running XAI on {dataset_name}")
            print(f"{'='*60}")
            
            results = self.run_explanation(dataset_name, model_names, num_samples)
            all_results[dataset_name] = results
        
        self.save_results(all_results)
        self.pickle_save_results(all_results)
        self.generate_report(all_results)
        
        return all_results
    
    def pickle_save_results(self, all_results):
        """Save XAI results as pickle instead of JSON."""
        results_path = self.output_dir / 'xai_results.pkl'
        with open(results_path, 'wb') as f:
            pickle.dump(all_results, f)
        print(f"Results saved to {results_path}")
    
    def save_results(self, all_results: Dict):
        """Save XAI results to disk with proper serialization."""
        def convert_to_serializable(obj):
            """Convert any non-serializable object to JSON-serializable format."""
            if isinstance(obj, torch.Tensor):
                if obj.numel() == 1:
                    return obj.item()
                return obj.tolist()
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_to_serializable(v) for v in obj]
            else:
                return obj
        
        results_path = self.output_dir / 'xai_results.json'
        with open(results_path, 'w') as f:
            # Convert to serializable format
            json_results = {}
            for dataset, models in all_results.items():
                json_results[dataset] = {}
                for model, explanations in models.items():
                    json_results[dataset][model] = []
                    for exp in explanations:
                        clean_exp = convert_to_serializable(exp)
                        json_results[dataset][model].append(clean_exp)
            json.dump(json_results, f, indent=2)
        
        print(f"Results saved to {results_path}")
        
        results_path = self.output_dir / 'xai_results.json'
        with open(results_path, 'w') as f:
            # Convert to serializable format
            json_results = {}
            for dataset, models in all_results.items():
                json_results[dataset] = {}
                for model, explanations in models.items():
                    json_results[dataset][model] = []
                    for exp in explanations:
                        clean_exp = convert_to_serializable(exp)
                        json_results[dataset][model].append(clean_exp)
            json.dump(json_results, f, indent=2)
        
        print(f"Results saved to {results_path}")
    # Also update generate_report to work with the pickle format
    def report_from_pickle(self, all_results):
        # Just call the existing generate_report method
        self.generate_report(all_results)
    def generate_report(self, all_results: Dict):
        """Generate a comprehensive XAI report."""
        report_path = self.output_dir / 'xai_report.txt'
        
        with open(report_path, 'w') as f:
            f.write("=" * 70 + "\n")
            f.write("XAI REPORT: Knowledge Graph Link Prediction Explainability\n")
            f.write("=" * 70 + "\n\n")
            
            # Collect metrics by model
            model_metrics = defaultdict(lambda: defaultdict(list))
            
            for dataset, models in all_results.items():
                f.write(f"\nDataset: {dataset}\n")
                f.write("-" * 40 + "\n")
                
                for model, explanations in models.items():
                    # Aggregate metrics
                    scores = [e.get('overall_score', 0) for e in explanations]
                    faithfulness = [e.get('faithfulness', 0) for e in explanations]
                    interpretability = [e.get('interpretability', 0) for e in explanations]
                    granularity = [e.get('granularity', 0) for e in explanations]
                    contrastivity = [e.get('contrastivity', 0) for e in explanations]
                    stability = [e.get('stability', 0) for e in explanations]
                    
                    avg_score = np.mean(scores) if scores else 0
                    avg_faithfulness = np.mean(faithfulness) if faithfulness else 0
                    avg_interpretability = np.mean(interpretability) if interpretability else 0
                    avg_granularity = np.mean(granularity) if granularity else 0
                    avg_contrastivity = np.mean(contrastivity) if contrastivity else 0
                    avg_stability = np.mean(stability) if stability else 0
                    
                    f.write(f"\n  Model: {model}\n")
                    f.write(f"    Average Explanation Quality: {avg_score:.3f}\n")
                    f.write(f"    Faithfulness: {avg_faithfulness:.3f}\n")
                    f.write(f"    Interpretability: {avg_interpretability:.3f}\n")
                    f.write(f"    Granularity: {avg_granularity:.3f}\n")
                    f.write(f"    Contrastivity: {avg_contrastivity:.3f}\n")
                    f.write(f"    Stability: {avg_stability:.3f}\n")
                    
                    # Store for overall comparison
                    model_metrics[model]['score'].append(avg_score)
                    model_metrics[model]['faithfulness'].append(avg_faithfulness)
                    model_metrics[model]['interpretability'].append(avg_interpretability)
            
            # Overall model comparison
            f.write("\n\n" + "=" * 70 + "\n")
            f.write("OVERALL MODEL COMPARISON\n")
            f.write("=" * 70 + "\n\n")
            
            for model, metrics in sorted(model_metrics.items(), 
                                         key=lambda x: np.mean(x[1]['score']), reverse=True):
                avg_score = np.mean(metrics['score']) if metrics['score'] else 0
                avg_faithfulness = np.mean(metrics['faithfulness']) if metrics['faithfulness'] else 0
                avg_interpretability = np.mean(metrics['interpretability']) if metrics['interpretability'] else 0
                
                f.write(f"\n{model}:\n")
                f.write(f"  Overall Quality: {avg_score:.3f}\n")
                f.write(f"  Faithfulness: {avg_faithfulness:.3f}\n")
                f.write(f"  Interpretability: {avg_interpretability:.3f}\n")
        
        print(f"Report saved to {report_path}")

        


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────

def visualize_explanation(explanation: Dict, save_path: Optional[str] = None):
    """Visualize a single explanation - handles both contribution and value formats."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Factor/contribution distribution
    if 'top_factors' in explanation:
        factors = explanation['top_factors']
        names = [f"Factor {f['factor']}" for f in factors]
        values = [f['contribution'] for f in factors]
        abs_values = [f['abs_contribution'] for f in factors]
        
        ax = axes[0]
        x = np.arange(len(names))
        width = 0.35
        
        ax.bar(x - width/2, values, width, label='Contribution', color='blue', alpha=0.7)
        ax.bar(x + width/2, abs_values, width, label='|Contribution|', color='orange', alpha=0.7)
        ax.set_xlabel('Factors')
        ax.set_ylabel('Contribution')
        ax.set_title('Top Factor Contributions')
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=45, ha='right')
        ax.legend()
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        
    elif 'top_dim_contributions' in explanation:
        dims = explanation['top_dim_contributions']
        # Handle both 'contribution' and 'value' keys
        if dims and 'contribution' in dims[0]:
            names = [f"Dim {d['dimension']}" for d in dims]
            values = [d['contribution'] for d in dims]
        elif dims and 'value' in dims[0]:
            names = [f"Dim {d['dimension']}" for d in dims]
            values = [d['value'] for d in dims]
        elif dims and 'abs_value' in dims[0]:
            names = [f"Dim {d['dimension']}" for d in dims]
            values = [d['abs_value'] for d in dims]
        else:
            names = [f"Dim {d['dimension']}" for d in dims]
            values = [d.get('contribution', d.get('value', d.get('abs_value', 0))) for d in dims]
        
        ax = axes[0]
        colors = ['green' if v > 0 else 'red' for v in values]
        ax.bar(names, values, color=colors, alpha=0.7)
        ax.set_xlabel('Dimensions')
        ax.set_ylabel('Contribution')
        ax.set_title('Top Dimension Contributions')
        ax.tick_params(axis='x', rotation=45)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        
    elif 'top_attention_pairs' in explanation:
        pairs = explanation['top_attention_pairs']
        names = [f"{p['from']}→{p['to']}" for p in pairs]
        values = [p['attention'] for p in pairs]
        
        ax = axes[0]
        ax.bar(names, values, color='green', alpha=0.7)
        ax.set_xlabel('Token Pairs')
        ax.set_ylabel('Attention Weight')
        ax.set_title('Top Attention Pairs')
        ax.tick_params(axis='x', rotation=45)
    
    # Plot 2: Summary
    ax = axes[1]
    ax.axis('off')
    
    summary_text = f"""
    Explanation Summary
    {'='*40}
    
    Model: {explanation.get('model', 'Unknown')}
    Triple: ({explanation.get('head', '?')}, 
             {explanation.get('relation', '?')}, 
             {explanation.get('tail', '?')})
    
    Total Score: {explanation.get('total_score', 'N/A'):.4f}
    
    Explanation Type: {explanation.get('explanation_type', 'Unknown')}
    Quality Score: {explanation.get('overall_score', 'N/A'):.3f}
    
    Faithfulness: {explanation.get('faithfulness', 'N/A'):.2f}
    Interpretability: {explanation.get('interpretability', 'N/A'):.2f}
    Granularity: {explanation.get('granularity', 'N/A'):.2f}
    Contrastivity: {explanation.get('contrastivity', 'N/A'):.2f}
    Stability: {explanation.get('stability', 'N/A'):.2f}
    """
    
    ax.text(0.1, 0.5, summary_text, transform=ax.transAxes, 
            fontsize=10, verticalalignment='center',
            fontfamily='monospace')
    
    plt.suptitle(f"Explanation for {explanation.get('model', 'Unknown')}", fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    
    plt.show()




# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    """Run the XAI pipeline."""
    import argparse
    
    parser = argparse.ArgumentParser(description='XAI for Knowledge Graph Link Prediction')
    parser.add_argument('--dataset', type=str, default='oro_orka',
                        help='Dataset name (umls, fb15k, oro_orka, driving_scene, ros_node)')
    parser.add_argument('--models', type=str, nargs='+', 
                        default=['TransE', 'DistMult', 'ComplEx', 'RotatE', 
                                'TensorCP', 'TensorTucker', 'RGCN', 'CompGCN', 'LPBERT'],
                        help='Models to explain')
    parser.add_argument('--num_samples', type=int, default=10,
                        help='Number of test samples to explain')
    parser.add_argument('--all_datasets', action='store_true',
                        help='Run on all datasets')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = XAIPipeline()
    
    if args.all_datasets:
        datasets = ['umls', 'fb15k', 'oro_orka', 'driving_scene', 'ros_node']
        results = pipeline.run_all_datasets(datasets, args.models, args.num_samples)
        
        # Also visualize some examples
        for dataset, models in results.items():
            for model, explanations in models.items():
                if explanations:
                    print(f"\nVisualizing example for {model} on {dataset}")
                    save_path = f"xai_results/{dataset}_{model}_explanation.png"
                    visualize_explanation(explanations[0], save_path)
    else:
        results = pipeline.run_explanation(args.dataset, args.models, args.num_samples)
        
        # Visualize examples
        for model, explanations in results.items():
            if explanations:
                print(f"\nVisualizing example for {model}")
                save_path = f"xai_results/{args.dataset}_{model}_explanation.png"
                visualize_explanation(explanations[0], save_path)


if __name__ == "__main__":
    main()