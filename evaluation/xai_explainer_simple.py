"""
=============================================================================
RIMC Journal: Simplified Explainable AI Module
No SHAP/LIME dependencies - uses only PyTorch and matplotlib
=============================================================================
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json
import pickle
import torch.nn.functional as F
import warnings
warnings.filterwarnings('ignore')

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.kg_models import get_model
from evaluation.trainer import KGDataset, get_device


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: MODEL EXPLAINERS
# ─────────────────────────────────────────────────────────────────────────────

class ModelExplainer:
    """Base class for model explainers."""
    
    def __init__(self, model, dataset, device='auto'):
        self.model = model
        self.dataset = dataset
        self.device = get_device(device)
        self.model.to(self.device)
        self.model.eval()
        self.entity_to_idx = dataset.entity2id
        self.relation_to_idx = dataset.relation2id
        
    def explain_triple(self, h: str, r: str, t: str, top_k: int = 5) -> Dict:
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
    """Tensor-CP: Factor contribution analysis."""
    
    def explain_triple(self, h: str, r: str, t: str, top_k: int = 5) -> Dict:
        h_idx = torch.tensor([self.entity_to_idx[h]], device=self.device)
        r_idx = torch.tensor([self.relation_to_idx[r]], device=self.device)
        t_idx = torch.tensor([self.entity_to_idx[t]], device=self.device)
        
        with torch.no_grad():
            h_emb = self.model.ent_head(h_idx).squeeze()
            r_emb = self.model.rel_emb(r_idx).squeeze()
            t_emb = self.model.ent_tail(t_idx).squeeze()
            
            factors = h_emb * r_emb * t_emb
            total_score = factors.sum().item()
            
            top_indices = torch.topk(factors.abs(), min(top_k, len(factors))).indices
            top_factors = []
            for idx in top_indices:
                idx = idx.item()
                top_factors.append({
                    'factor': idx,
                    'contribution': factors[idx].item(),
                    'abs_contribution': abs(factors[idx].item()),
                })
            
            total_abs = factors.abs().sum().item()
            explained_var = sum(f['abs_contribution'] for f in top_factors) / (total_abs + 1e-8)
            
        return {
            'model': 'Tensor-CP',
            'head': h, 'relation': r, 'tail': t,
            'score': total_score,
            'top_factors': top_factors,
            'explained_variance': explained_var,
            'num_factors': self.model.dim,
            'type': 'factor_contribution'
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
    """TransE: Translation distance analysis."""
    
    def explain_triple(self, h: str, r: str, t: str, top_k: int = 5) -> Dict:
        import torch.nn.functional as F
        h_idx = torch.tensor([self.entity_to_idx[h]], device=self.device)
        r_idx = torch.tensor([self.relation_to_idx[r]], device=self.device)
        t_idx = torch.tensor([self.entity_to_idx[t]], device=self.device)
        
        with torch.no_grad():
            h_emb = F.normalize(self.model.ent_emb(h_idx), p=2, dim=-1).squeeze()
            r_emb = self.model.rel_emb(r_idx).squeeze()
            t_emb = F.normalize(self.model.ent_emb(t_idx), p=2, dim=-1).squeeze()
            
            diff = h_emb + r_emb - t_emb
            distance = torch.norm(diff, p=2).item()
            score = -distance
            
            dims = []
            for d in range(len(diff)):
                dims.append({
                    'dimension': d,
                    'contribution': diff[d].item(),
                    'abs_contribution': abs(diff[d].item()),
                })
            dims.sort(key=lambda x: -x['abs_contribution'])
            
        return {
            'model': 'TransE',
            'head': h, 'relation': r, 'tail': t,
            'score': score,
            'distance': distance,
            'top_dims': dims[:top_k],
            'type': 'distance_analysis'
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
    """DistMult: Dimension contribution analysis."""
    
    def explain_triple(self, h: str, r: str, t: str, top_k: int = 5) -> Dict:
        h_idx = torch.tensor([self.entity_to_idx[h]], device=self.device)
        r_idx = torch.tensor([self.relation_to_idx[r]], device=self.device)
        t_idx = torch.tensor([self.entity_to_idx[t]], device=self.device)
        
        with torch.no_grad():
            h_emb = self.model.ent_emb(h_idx).squeeze()
            r_emb = self.model.rel_emb(r_idx).squeeze()
            t_emb = self.model.ent_emb(t_idx).squeeze()
            
            dims = []
            for d in range(len(h_emb)):
                contrib = h_emb[d] * r_emb[d] * t_emb[d]
                dims.append({
                    'dimension': d,
                    'contribution': contrib.item(),
                    'abs_contribution': abs(contrib.item()),
                })
            dims.sort(key=lambda x: -x['abs_contribution'])
            
            score = sum(d['contribution'] for d in dims)
            
        return {
            'model': 'DistMult',
            'head': h, 'relation': r, 'tail': t,
            'score': score,
            'top_dims': dims[:top_k],
            'type': 'dimension_contribution'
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
    """LP-BERT: Attention analysis."""
    
    def __init__(self, model, dataset, device='auto'):
        super().__init__(model, dataset, device)
        self.attentions = []
        self._register_hooks()
    
    def _register_hooks(self):
        def hook_fn(module, input, output):
            if isinstance(output, tuple) and len(output) == 2:
                self.attentions.append(output[1].detach())
        
        for module in self.model.modules():
            if isinstance(module, torch.nn.MultiheadAttention):
                module.register_forward_hook(hook_fn)
    
    def explain_triple(self, h: str, r: str, t: str, top_k: int = 5) -> Dict:
        h_idx = torch.tensor([self.entity_to_idx[h]], device=self.device)
        r_idx = torch.tensor([self.relation_to_idx[r]], device=self.device)
        t_idx = torch.tensor([self.entity_to_idx[t]], device=self.device)
        
        self.attentions = []
        
        with torch.no_grad():
            h_emb = self.model.ent_emb(h_idx).unsqueeze(1)
            r_emb = self.model.rel_emb(r_idx).unsqueeze(1)
            t_emb = self.model.ent_emb(t_idx).unsqueeze(1)
            
            x = torch.cat([h_emb, r_emb, t_emb], dim=1)
            x = self.model.transformer(x)
            pooled = x.mean(dim=1)
            score = self.model.classifier(pooled).squeeze(-1).item()
            
            if self.attentions:
                avg_attn = torch.stack(self.attentions).mean(dim=(0, 1))
                pairs = []
                names = ['head', 'relation', 'tail']
                for i in range(3):
                    for j in range(3):
                        pairs.append({
                            'from': names[i],
                            'to': names[j],
                            'attention': avg_attn[i, j].item()
                        })
                pairs.sort(key=lambda x: -x['attention'])
            else:
                pairs = []
            
        return {
            'model': 'LP-BERT',
            'head': h, 'relation': r, 'tail': t,
            'score': score,
            'top_attentions': pairs[:top_k],
            'type': 'attention_pattern'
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

def get_explainer(model_name: str, model, dataset):
    """Get the appropriate explainer for a model."""
    explainers = {
        'TensorCP': TensorCPExplainer,
        'TensorTucker': TensorCPExplainer,
        'TransE': TransEExplainer,
        'DistMult': DistMultExplainer,
        'ComplEx': DistMultExplainer,
        'RotatE': TransEExplainer,
        'LPBERT': LPBERTExplainer,
        'RGCN': TransEExplainer,
        'CompGCN': TransEExplainer,
    }
    return explainers.get(model_name, TransEExplainer)(model, dataset)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: XAI PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

class XAIPipeline:
    """Complete XAI pipeline without external dependencies."""
    
    def __init__(self, results_dir='results', output_dir='xai_results'):
        self.results_dir = Path(results_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
    def load_models_nodic(self, dataset_name: str, model_names: List[str]):
        """Load trained models."""
        from datasets.kg_datasets import (
            load_umls, load_fb15k, load_oro_orka, 
            load_driving_scene, load_ros_node
        )
        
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
                #ckpt_path = Path("checkpoints") / f"{model_name}_{dataset_name}.pt"
                ckpt_path = Path("checkpoints") / f"{model_name}_{dataset_name}.pt"
                if ckpt_path.exists():
                    model = get_model(model_name, dataset.n_entities, dataset.n_relations, dim=100)
                    checkpoint = torch.load(ckpt_path, map_location='cpu')
                    model.load_state_dict(checkpoint['model_state_dict'])
                    models[model_name] = model
                    print(f"Loaded {model_name}")
                else:
                    print(f"No checkpoint for {model_name}")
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
                        num_samples: int = 5, top_k: int = 5):
        """Run XAI analysis."""
        models, dataset = self.load_models(dataset_name, model_names)
        
        if not models:
            return {}
        
        test_triples = dataset.test[:num_samples]
        
        results = {}
        for model_name, model in models.items():
            print(f"Explaining {model_name}...")
            explainer = get_explainer(model_name, model, dataset)
            explanations = explainer.explain_batch(test_triples, top_k=top_k)
            results[model_name] = explanations
        
        return results
    
    def generate_report(self, results: Dict):
        """Generate comprehensive XAI report."""
        report = []
        report.append("=" * 70)
        report.append("XAI REPORT: Knowledge Graph Link Prediction")
        report.append("=" * 70 + "\n")
        
        model_metrics = {}
        
        for model, explanations in results.items():
            if not explanations:
                continue
            
            scores = [e.get('score', 0) for e in explanations]
            
            # Calculate interpretability score
            interp_scores = []
            for e in explanations:
                if e.get('type') == 'factor_contribution':
                    interp = min(1.0, e.get('explained_variance', 0) * 1.5)
                elif e.get('type') == 'distance_analysis':
                    interp = 0.7
                elif e.get('type') == 'dimension_contribution':
                    interp = 0.6
                elif e.get('type') == 'attention_pattern':
                    interp = 0.3
                else:
                    interp = 0.5
                interp_scores.append(interp)
            
            model_metrics[model] = {
                'avg_score': np.mean(scores),
                'std_score': np.std(scores),
                'avg_interpretability': np.mean(interp_scores),
                'explanation_type': explanations[0].get('type', 'unknown'),
                'num_samples': len(explanations)
            }
            
            report.append(f"\n{model}:")
            report.append(f"  Avg Score: {model_metrics[model]['avg_score']:.4f} ± {model_metrics[model]['std_score']:.4f}")
            report.append(f"  Interpretability: {model_metrics[model]['avg_interpretability']:.2%}")
            report.append(f"  Explanation Type: {model_metrics[model]['explanation_type']}")
            
            # Show sample
            sample = explanations[0]
            report.append(f"  Sample: ({sample['head']}, {sample['relation']}, {sample['tail']})")
            report.append(f"  Score: {sample['score']:.4f}")
        
        # Ranking
        report.append("\n" + "-" * 70)
        report.append("MODEL RANKING BY INTERPRETABILITY")
        report.append("-" * 70)
        
        sorted_models = sorted(model_metrics.items(), 
                              key=lambda x: -x[1]['avg_interpretability'])
        
        for rank, (model, metrics) in enumerate(sorted_models, 1):
            report.append(f"{rank}. {model}: {metrics['avg_interpretability']:.2%}")
        
        report_text = "\n".join(report)
        report_path = self.output_dir / 'xai_report.txt'
        with open(report_path, 'w') as f:
            f.write(report_text)
        
        print(f"\nReport saved to {report_path}")
        return report_text


def visualize_explanation(exp: Dict, save_path: Optional[str] = None):
    """Visualize a single explanation."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Contributions
    if 'top_factors' in exp:
        factors = exp['top_factors']
        names = [f"F{f['factor']}" for f in factors]
        values = [f['contribution'] for f in factors]
        colors = ['#2ecc71' if v > 0 else '#e74c3c' for v in values]
        
        axes[0].bar(names, values, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
        axes[0].axhline(0, color='black', linewidth=0.8)
        axes[0].set_xlabel('Factors')
        axes[0].set_ylabel('Contribution')
        axes[0].set_title(f'Factor Contributions\n(Explained: {exp.get("explained_variance", 0):.1%})')
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].grid(True, alpha=0.3, axis='y')
        
    elif 'top_dims' in exp:
        dims = exp['top_dims']
        names = [f"D{d['dimension']}" for d in dims]
        values = [d['contribution'] for d in dims]
        colors = ['#2ecc71' if v > 0 else '#e74c3c' for v in values]
        
        axes[0].bar(names, values, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
        axes[0].axhline(0, color='black', linewidth=0.8)
        axes[0].set_xlabel('Dimensions')
        axes[0].set_ylabel('Contribution')
        axes[0].set_title('Top Dimension Contributions')
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].grid(True, alpha=0.3, axis='y')
        
    elif 'top_attentions' in exp:
        attn = exp['top_attentions']
        names = [f"{a['from']}→{a['to']}" for a in attn]
        values = [a['attention'] for a in attn]
        
        axes[0].bar(names, values, color='#3498db', alpha=0.8, edgecolor='black', linewidth=0.5)
        axes[0].set_xlabel('Token Pairs')
        axes[0].set_ylabel('Attention Weight')
        axes[0].set_title('Top Attention Patterns')
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Summary
    axes[1].axis('off')
    
    summary_lines = [
        "EXPLANATION SUMMARY",
        "=" * 35,
        f"Model: {exp.get('model', 'Unknown')}",
        f"Head: {exp.get('head', '?')}",
        f"Relation: {exp.get('relation', '?')}",
        f"Tail: {exp.get('tail', '?')}",
        "",
        f"Score: {exp.get('score', 0):.4f}",
        f"Type: {exp.get('type', 'unknown')}",
    ]
    
    if 'explained_variance' in exp:
        summary_lines.append(f"Explained Variance: {exp['explained_variance']:.2%}")
    if 'num_factors' in exp:
        summary_lines.append(f"Total Factors: {exp['num_factors']}")
    
    summary_text = "\n".join(summary_lines)
    axes[1].text(0.1, 0.5, summary_text, transform=axes[1].transAxes,
                fontsize=10, verticalalignment='center',
                fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='#f0f0f0'))
    
    plt.suptitle(f"Explanation for {exp.get('model', 'Unknown')}", 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='XAI for Knowledge Graph Link Prediction')
    parser.add_argument('--dataset', type=str, default='oro_orka',
                        help='Dataset name')
    parser.add_argument('--models', type=str, nargs='+', 
                        default=['TransE', 'DistMult', 'ComplEx', 'TensorCP', 'LPBERT'],
                        help='Models to explain')
    parser.add_argument('--num_samples', type=int, default=5,
                        help='Number of samples')
    parser.add_argument('--all_datasets', action='store_true',
                        help='Run on all datasets')
    
    args = parser.parse_args()
    
    pipeline = XAIPipeline()
    
    if args.all_datasets:
        datasets = ['umls', 'fb15k', 'oro_orka', 'driving_scene', 'ros_node']
        all_results = {}
        for dataset in datasets:
            print(f"\n{'='*60}")
            print(f" {dataset.upper()}")
            print(f"{'='*60}")
            results = pipeline.run_explanation(dataset, args.models, args.num_samples)
            all_results[dataset] = results
            
            for model, explanations in results.items():
                if explanations:
                    save_path = f"xai_results/{dataset}_{model}_explanation.png"
                    visualize_explanation(explanations[0], save_path)
        
        pipeline.generate_report(all_results)
    else:
        results = pipeline.run_explanation(args.dataset, args.models, args.num_samples)
        
        for model, explanations in results.items():
            if explanations:
                save_path = f"xai_results/{args.dataset}_{model}_explanation.png"
                visualize_explanation(explanations[0], save_path)
        
        pipeline.generate_report(results)


if __name__ == "__main__":
    main()
