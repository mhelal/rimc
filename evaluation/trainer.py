"""
=============================================================================
RIMC Journal Experiment: Training and Evaluation Engine
=============================================================================
File: evaluation/trainer.py
Authors: Manal Helal, Hammad Khawaja
Institution: University of Hertfordshire

Description:
    This module provides the training loop, evaluation metrics, and
    hyperparameter optimisation framework for all nine link prediction
    models across all five datasets.

    Evaluation Metrics:
        - MRR   (Mean Reciprocal Rank): Primary ranking metric.
                MRR = (1/|T|) * Σ_{(h,r,t) ∈ T} 1/rank(t)
        - Hits@1: Proportion of correct tails ranked first (exact match).
        - Hits@3: Proportion of correct tails ranked in top 3.
        - Hits@10: Proportion of correct tails ranked in top 10.
        - Training Time (seconds): Wall-clock time for full training.
        - Inference Latency (ms): Per-triple inference time.
        - Memory Footprint (MB): Peak GPU/CPU memory during inference.
        - Parameter Count: Total trainable parameters.

    Negative Sampling:
        For each positive triple (h, r, t), we generate k_neg negative
        samples by randomly corrupting either the head or tail entity.
        We use the filtered setting (removing known true triples from
        the negative sample pool) for fair evaluation.

Usage:
    from evaluation.trainer import Trainer
    trainer = Trainer(model, dataset, config)
    results = trainer.train_and_evaluate()

Requirements:
    pip install torch optuna tqdm
=============================================================================
"""

import os
import time
import random
import tracemalloc
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm
import torch.nn.functional as F

import pickle
import json
import scipy.stats as stats

def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def calculate_statistics(results: list) -> Dict:
    """
    Calculate statistics across multiple runs.
    
    Args:
        results: List of result dictionaries from multiple seeds
    
    Returns:
        Dictionary with mean, std, min, max, and confidence intervals
    """
    import scipy.stats as stats
    
    metrics = ['mrr', 'hits@1', 'hits@3', 'hits@10']
    stats_results = {}
    
    for metric in metrics:
        values = [r[metric] for r in results if r.get(metric) is not None]
        if values:
            mean_val = np.mean(values)
            std_val = np.std(values)
            n = len(values)
            # 95% confidence interval
            ci = stats.t.interval(0.95, df=n-1, loc=mean_val, scale=std_val/np.sqrt(n))
            
            stats_results[metric] = {
                'mean': mean_val,
                'std': std_val,
                'min': min(values),
                'max': max(values),
                'ci_lower': ci[0],
                'ci_upper': ci[1],
                'n_runs': n
            }
    
    return stats_results
# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_CONFIG = {
    "dim":           100,       # Embedding dimension
    "lr":            1e-3,      # Learning rate
    "weight_decay":  1e-5,      # L2 regularisation
    "batch_size":    512,       # Training batch size
    "n_epochs":      100,       # Maximum training epochs
    "patience":      15,        # Early stopping patience
    "k_neg":         64,        # Negative samples per positive triple
    "margin":        1.0,       # Margin for margin-based loss
    "loss_type":     "bce",     # 'bce', 'margin', or 'softmax'
    "eval_batch":    256,       # Batch size for evaluation
    "device":        "auto",    # 'auto', 'cuda', or 'cpu'
    "seed":          42,
    "eval_every":    20,        # Validate every N epochs
    "checkpoint_every": 10,     # Save a resume checkpoint every N epochs
    "checkpoint_path":  None,   # Set per (model,dataset,seed) by the caller
    "max_val_triples":  0,      # 0 = score full valid set; >0 caps it (large KGs)
}

FB15K_CONFIG = {
    **DEFAULT_CONFIG,
    "lr": 5e-4,        # Lower learning rate for larger dataset
    "batch_size": 256, # Smaller batch size
    "k_neg": 32,       # Fewer negative samples
    "n_epochs": 200,
}

# Per-dataset overrides for very large entity sets, where scoring the full
# valid set against all entities every check is the wall-clock bottleneck.
# Only validation is capped; test evaluation always uses the full split.
LARGE_DATASET_VAL_CAP = {
    "yago3_10": 2000,   # 123k entities: cap valid at 2000 triples per check
}

# Bump this whenever a model-code change makes previously-saved checkpoints
# invalid (e.g. the DistMult/ComplEx/TensorCP init-scale fix: weights saved by
# the old xavier-init code are frozen at score~0, and resuming them resurrects
# the bug). A checkpoint whose stored version != CKPT_VERSION is ignored and
# training restarts fresh under the current code. This prevents a stale
# pre-fix checkpoint from silently overwriting freshly-initialised weights and
# saving a garbage result (as happened to wn18rr DistMult seed 4).
CKPT_VERSION = 2   # v2: trilinear init fix (normal std=0.5)


class _StaleCheckpoint(Exception):
    """Raised internally when a checkpoint's code version is incompatible, so
    training falls through to a fresh start instead of resuming stale weights."""
    pass
def get_device(preference: str = "auto") -> torch.device:
    """Select the best available device."""
    if preference == "cuda" or (preference == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: DATASET WRAPPER
# ─────────────────────────────────────────────────────────────────────────────

class KGDataset:
    """
    Wrapper around a loaded dataset dictionary that provides:
        - Triple indexing (string → integer)
        - Negative sampling
        - Filtered evaluation sets (true triples per (h,r) pair)
    """

    def __init__(self, dataset: Dict):
        # Handle both naming conventions
        self.name = dataset.get("name", "unknown")
        
        # Support both entity_to_idx (from loaders) and entity2id (expected)
        if "entity_to_idx" in dataset:
            self.entity2id = dataset["entity_to_idx"]
            self.relation2id = dataset["relation_to_idx"]
        else:
            self.entity2id = dataset.get("entity2id", {})
            self.relation2id = dataset.get("relation2id", {})
        
        self.n_entities = dataset["n_entities"]
        self.n_relations = dataset["n_relations"]

        # Convert string triples to integer indices if needed
        self.train = self._index(dataset["train"])
        self.valid = self._index(dataset.get("valid", []))
        self.test = self._index(dataset["test"])

        # Build true-triple index for filtered evaluation
        self.true_tails = self._build_true_index()

    def _index(self, triples: List[Tuple]) -> np.ndarray:
        """Convert string triples to integer index array."""
        if not triples:
            return np.array([], dtype=np.int64).reshape(0, 3)
        
        result = []
        for triple in triples:
            if len(triple) != 3:
                continue
            h, r, t = triple
            
            # Handle if already indices
            if isinstance(h, int) or (isinstance(h, np.integer)):
                result.append([int(h), int(r), int(t)])
            else:
                h_id = self.entity2id.get(h, 0)
                r_id = self.relation2id.get(r, 0)
                t_id = self.entity2id.get(t, 0)
                result.append([h_id, r_id, t_id])
        return np.array(result, dtype=np.int64)

    def _build_true_index(self) -> Dict:
        """Build index of all known true (h, r) → {t} mappings."""
        true_tails = {}
        for split in [self.train, self.valid, self.test]:
            for triple in split:
                if len(triple) == 3:
                    h, r, t = triple
                    key = (int(h), int(r))
                    if key not in true_tails:
                        true_tails[key] = set()
                    true_tails[key].add(int(t))
        return true_tails

    def get_negative_samples(self, batch: np.ndarray, k_neg: int) -> np.ndarray:
        """
        Generate negative samples by corrupting head or tail.

        For each positive triple (h, r, t), generate k_neg negatives
        by randomly replacing either h or t with a random entity.

        Args:
            batch: Array of shape (B, 3) with positive triples.
            k_neg: Number of negatives per positive.

        Returns:
            neg: Array of shape (B * k_neg, 3) with negative triples.
        """
        if len(batch) == 0:
            return np.array([], dtype=np.int64).reshape(0, 3)
        
        B = len(batch)
        neg = np.tile(batch, (k_neg, 1))  # (B*k_neg, 3)
        for i in range(B * k_neg):
            orig_idx = i % B
            h, r, t = batch[orig_idx]
            if random.random() < 0.5:
                # Corrupt tail
                for _ in range(100):  # Max attempts
                    t_neg = random.randint(0, self.n_entities - 1)
                    if t_neg not in self.true_tails.get((int(h), int(r)), set()):
                        break
                neg[i, 2] = t_neg
            else:
                # Corrupt head
                for _ in range(100):  # Max attempts
                    h_neg = random.randint(0, self.n_entities - 1)
                    if h_neg not in self.true_tails.get((int(h), int(r)), set()):
                        break
                neg[i, 0] = h_neg
        return neg


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: LOSS FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def bce_loss(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> torch.Tensor:
    """
    Binary Cross-Entropy loss for link prediction.

    Positive triples are labelled 1, negatives are labelled 0.
    This is the standard loss used for DistMult, ComplEx, and CP.
    """
    pos_labels = torch.ones_like(pos_scores)
    neg_labels = torch.zeros_like(neg_scores)
    scores = torch.cat([pos_scores, neg_scores])
    '''
    In UMLS With

    k_neg = 64

    you have per batch.:

    512 positives
    32768 negatives

    That is a huge imbalance.
    '''



    labels = torch.cat([pos_labels, neg_labels])
    return F.binary_cross_entropy_with_logits(
            scores,
            labels,  # add the following to reduce the imbalance
            pos_weight=torch.tensor(
                [neg_scores.numel()/pos_scores.numel()],
                device=scores.device
            )
        )


def margin_loss(pos_scores: torch.Tensor, neg_scores: torch.Tensor,
                margin: float = 1.0) -> torch.Tensor:
    """
    Margin-based ranking loss for link prediction.

    score(pos) should be at least `margin` higher than score(neg).
    This is the standard loss used for TransE and RotatE.

    loss = max(0, margin - score(pos) + score(neg))
    """
    # Repeat pos_scores to match neg_scores shape
    k_neg = neg_scores.shape[0] // pos_scores.shape[0]
    pos_rep = pos_scores.repeat_interleave(k_neg)
    return torch.clamp(margin - pos_rep + neg_scores, min=0).mean()




# Then in the softmax_loss function, use F.logsigmoid:
def softmax_loss(pos_scores: torch.Tensor, neg_scores: torch.Tensor) -> torch.Tensor:
    """
    Self-adversarial negative sampling loss (RotatE-style).
    """
    k_neg = neg_scores.shape[0] // pos_scores.shape[0]
    neg_reshaped = neg_scores.view(-1, k_neg)  # (B, k_neg)
    weights = torch.softmax(neg_reshaped, dim=-1).detach()
    # Use F.logsigmoid (from torch.nn.functional)
    neg_loss = -(weights * F.logsigmoid(-neg_reshaped)).sum(dim=-1).mean()
    pos_loss = -F.logsigmoid(pos_scores).mean()
    return pos_loss + neg_loss


# Make F available
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: EVALUATION METRICS
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(model: nn.Module, dataset: KGDataset, split: str = "test",
             batch_size: int = 256, device: torch.device = None,
             filtered: bool = True, max_eval_triples: int = 0) -> Dict:
    """
    Filtered link-prediction evaluation with correct tie-breaking.

    Fixes over the previous version:
      1. The split under evaluation is held in `eval_data` and is never
         clobbered by the index-building loop (previously `split_data` was
         reassigned to 'test', so split='valid' silently scored the test set).
      2. Average ("realistic") tie-breaking: a collapsed model that emits
         identical scores now gets rank ~= n_entities/2 (MRR ~ 0) instead of a
         spurious rank 1 (MRR = 1.0). This is what previously produced the
         impossible MRR=1.0 on FB15k-237 / WN18RR.
      3. Degenerate-score guard: if every score is identical the run is
         reported as failed rather than emitting a perfect score.

    Standard filtered protocol (Bordes et al., 2013): for each test triple
    (h, r, t), score all candidate tails, remove all OTHER known-true tails
    for (h, r) from competition, then rank the gold tail t.
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()

    # --- the split we actually score on (never reassigned below) ---
    eval_data = getattr(dataset, split)
    if len(eval_data) == 0:
        return {"mrr": 0, "hits@1": 0, "hits@3": 0, "hits@10": 0,
                "inference_ms": 0, "n_test_triples": 0}

    # Optional deterministic subsampling of the split being scored. Used ONLY
    # for validation on very large entity sets (e.g. YAGO3-10, 123k entities),
    # where scoring every valid triple against all entities dominates wall-clock
    # time. A fixed seed makes the subsample identical across epochs, so the
    # early-stopping signal stays consistent (we are tracking relative MRR, not
    # its absolute value). NEVER pass max_eval_triples>0 for the test split:
    # final reported metrics must use the full split.
    if max_eval_triples and len(eval_data) > max_eval_triples:
        rng = np.random.RandomState(12345)          # fixed => same rows each call
        sel = rng.choice(len(eval_data), size=max_eval_triples, replace=False)
        sel.sort()
        eval_data = eval_data[sel]

    ranks = []
    total_inference_time = 0.0
    degenerate_batches = 0

    # --- filtered index: all known-true tails for each (h, r) across splits ---
    all_true_tails = {k: set(v) for k, v in dataset.true_tails.items()}
    for sn in ['train', 'valid', 'test']:
        for triple in getattr(dataset, sn):
            if len(triple) == 3:
                h, r, t = triple
                key = (int(h), int(r))
                all_true_tails.setdefault(key, set()).add(int(t))

    # Detect once whether the model supports batched 1-N scoring, i.e.
    # score(h[B], r[B], all_entities[N]) -> (B, N). Embedding models do;
    # some transformer/GNN models don't and use the per-triple fallback.
    all_tails = torch.arange(dataset.n_entities, device=device)

    def score_all_tails_1n(h_idx, r_idx):
        """Return (B, N) score matrix for a batch, or None if unsupported."""
        B = h_idx.shape[0]
        N = dataset.n_entities
        try:
            h_exp = h_idx.unsqueeze(1).expand(B, N).reshape(-1)
            r_exp = r_idx.unsqueeze(1).expand(B, N).reshape(-1)
            t_exp = all_tails.unsqueeze(0).expand(B, N).reshape(-1)
            if hasattr(model, 'score'):
                try:
                    flat = model.score(h_exp, r_exp, t_exp)
                except TypeError:
                    flat = model.score(h_exp, r_exp, t_exp, adj=None)
            else:
                flat = model(h_exp, r_exp, t_exp)
            if flat.numel() != B * N:
                return None
            return flat.view(B, N)
        except Exception:
            return None

    def rank_from_scores(scores_row, h_i, r_i, gold_idx):
        """Filtered rank of gold_idx within a 1-D score vector (length N)."""
        gold_score = scores_row[gold_idx].clone()
        if filtered:
            for tt in all_true_tails.get((int(h_i), int(r_i)), ()):  # noqa
                if tt != gold_idx:
                    scores_row[tt] = float('-inf')
        higher = int((scores_row > gold_score).sum().item())
        ties = int((scores_row == gold_score).sum().item())
        finite = scores_row[torch.isfinite(scores_row)]
        degenerate = (finite.numel() > 1 and
                      torch.allclose(finite.max(), finite.min()))
        return higher + (ties + 1) / 2.0, degenerate

    with torch.no_grad():
        # Bound the 1-N score matrix (B x N) memory. For large entity sets,
        # shrink the effective batch so B*N stays under a fixed budget. TuckER's
        # dense core allocates larger intermediates than DistMult/ComplEx, so we
        # keep this conservative to leave eval headroom on a 12 GB GPU.
        MAX_CELLS = 2_000_000  # conservative; ~8 MB fp32 per matrix
        fast_bs = max(1, min(batch_size, MAX_CELLS // max(1, dataset.n_entities)))

        for i in range(0, len(eval_data), fast_bs):
            batch = eval_data[i:i + fast_bs]
            B = len(batch)

            h_idx = torch.tensor(batch[:, 0], dtype=torch.long, device=device)
            r_idx = torch.tensor(batch[:, 1], dtype=torch.long, device=device)
            t_idx = torch.tensor(batch[:, 2], dtype=torch.long, device=device)

            t_start = time.time()

            # Fast path: one batched forward for the whole batch.
            score_mat = score_all_tails_1n(h_idx, r_idx)

            if score_mat is not None:
                for j in range(B):
                    rank, degen = rank_from_scores(
                        score_mat[j], int(h_idx[j]), int(r_idx[j]),
                        int(t_idx[j]))
                    ranks.append(rank)
                    if degen:
                        degenerate_batches += 1
            else:
                # Fallback: per-triple scoring (transformers / GNNs / any model
                # whose 1-N fast path returned None). Score candidate tails in
                # CHUNKS so we never materialise all N entities at once — this is
                # what OOM'd TensorTucker on WN18RR (N=40,559) during evaluation.
                ENT_CHUNK = max(1, min(dataset.n_entities,
                                       4_000_000 // max(1, 1)))
                # cap chunk to a safe fixed size regardless of dataset
                ENT_CHUNK = min(ENT_CHUNK, 8192)
                for j in range(B):
                    score_pieces = []
                    for c0 in range(0, dataset.n_entities, ENT_CHUNK):
                        c1 = min(c0 + ENT_CHUNK, dataset.n_entities)
                        cand = all_tails[c0:c1]
                        h_j = h_idx[j].unsqueeze(0).expand(cand.shape[0])
                        r_j = r_idx[j].unsqueeze(0).expand(cand.shape[0])
                        if hasattr(model, 'score'):
                            try:
                                sc = model.score(h_j, r_j, cand)
                            except TypeError:
                                sc = model.score(h_j, r_j, cand, adj=None)
                        else:
                            sc = model(h_j, r_j, cand)
                        score_pieces.append(sc.detach())
                    scores = torch.cat(score_pieces, dim=0)
                    rank, degen = rank_from_scores(
                        scores, int(h_idx[j]), int(r_idx[j]), int(t_idx[j]))
                    ranks.append(rank)
                    if degen:
                        degenerate_batches += 1
                    del score_pieces, scores

            total_inference_time += time.time() - t_start

    ranks = np.asarray(ranks, dtype=np.float64)
    n = len(ranks)
    if n == 0:
        return {"mrr": 0, "hits@1": 0, "hits@3": 0, "hits@10": 0,
                "inference_ms": 0, "n_test_triples": 0}

    # If essentially every triple collapsed, the model did not learn:
    # report failure instead of an artefactual perfect score.
    if degenerate_batches >= n:
        return {"mrr": 0.0, "hits@1": 0.0, "hits@3": 0.0, "hits@10": 0.0,
                "inference_ms": round((total_inference_time / n) * 1000, 3),
                "n_test_triples": n, "error": "degenerate_scores"}

    mrr = float(np.mean(1.0 / ranks))
    hits1 = float(np.mean(ranks <= 1))
    hits3 = float(np.mean(ranks <= 3))
    hits10 = float(np.mean(ranks <= 10))
    inference_ms = (total_inference_time / n) * 1000

    result = {
        "mrr":            round(mrr, 4),
        "hits@1":         round(hits1, 4),
        "hits@3":         round(hits3, 4),
        "hits@10":        round(hits10, 4),
        "inference_ms":   round(inference_ms, 3),
        "n_test_triples": n,
    }
    # Sanity flag: a correct filtered protocol cannot give ~1.0 on
    # FB15k-237 / WN18RR (SOTA ~0.35 / ~0.48). Surface it rather than hide it.
    if mrr >= 0.999 and dataset.name in ("fb15k_237", "wn18rr", "fb15k",
                                         "yago3_10"):
        result["warning"] = "implausible_mrr_check_leakage"
    return result
def check_dataset_splits(dataset):
    """Diagnostic to verify dataset splits."""
    print(f"\nDataset: {dataset.name}")
    print(f"Entities: {dataset.n_entities}")
    print(f"Relations: {dataset.n_relations}")
    print(f"Train: {len(dataset.train)} triples")
    print(f"Valid: {len(dataset.valid)} triples")
    print(f"Test: {len(dataset.test)} triples")
    
    # Check if train, valid, test are disjoint
    train_set = set([tuple(t) for t in dataset.train])
    valid_set = set([tuple(t) for t in dataset.valid])
    test_set = set([tuple(t) for t in dataset.test])
    
    overlap_train_valid = len(train_set & valid_set)
    overlap_train_test = len(train_set & test_set)
    overlap_valid_test = len(valid_set & test_set)
    
    print(f"Train-Valid overlap: {overlap_train_valid}")
    print(f"Train-Test overlap: {overlap_train_test}")
    print(f"Valid-Test overlap: {overlap_valid_test}")
    
    # Check entity range
    all_entities = set()
    for split in [dataset.train, dataset.valid, dataset.test]:
        for triple in split:
            all_entities.add(int(triple[0]))
            all_entities.add(int(triple[2]))
    
    print(f"Entities in triples: {len(all_entities)}")
    print(f"n_entities in dataset: {dataset.n_entities}")
    
    # Check relation range
    all_relations = set()
    for split in [dataset.train, dataset.valid, dataset.test]:
        for triple in split:
            all_relations.add(int(triple[1]))
    
    print(f"Relations in triples: {len(all_relations)}")
    print(f"n_relations in dataset: {dataset.n_relations}")
# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: TRAINER CLASS
# ─────────────────────────────────────────────────────────────────────────────

class Trainer:
    """
    Unified training and evaluation wrapper for all KGE models.

    Handles:
        - Training loop with early stopping
        - Negative sampling
        - Validation-based model selection
        - Timing and memory profiling
        - Results collection

    Example:
        trainer = Trainer(model, kg_dataset, config)
        results = trainer.train_and_evaluate()
    """

    def __init__(self, model: nn.Module, dataset: KGDataset,
                 config: Optional[Dict] = None, evaluator=None):
        if dataset.name ==  "fb15k_237":   
            self.config = {**DEFAULT_CONFIG, **(config or {})}
        else:
            self.config = {**FB15K_CONFIG, **(config or {})}

        # Auto-cap validation size on very large datasets unless the caller has
        # explicitly set max_val_triples. Test evaluation is never affected.
        if (config or {}).get("max_val_triples") is None \
                and self.config.get("max_val_triples", 0) == 0 \
                and dataset.name in LARGE_DATASET_VAL_CAP:
            self.config["max_val_triples"] = LARGE_DATASET_VAL_CAP[dataset.name]
        self.device = get_device(self.config["device"])
        self.model = model.to(self.device)
        self.dataset = dataset
        self.current_epoch = 0
        # Evaluation function to use. Defaults to the binary filtered evaluate;
        # for hyper-relational (n-ary) datasets the caller passes evaluate_nary.
        self.evaluator = evaluator if evaluator is not None else evaluate

        # Set up optimiser
        self.optimiser = optim.Adam(
            model.parameters(),
            lr=self.config["lr"],
            weight_decay=self.config["weight_decay"]
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimiser, patience=5, factor=0.5
        )

        # Select loss function
        loss_map = {
            "bce":     bce_loss,
            "margin":  lambda p, n: margin_loss(p, n, self.config["margin"]),
            "softmax": softmax_loss,
        }
        self.loss_fn = loss_map[self.config["loss_type"]]

        random.seed(self.config["seed"])
        np.random.seed(self.config["seed"])
        torch.manual_seed(self.config["seed"])

    def _get_batch(self, indices: np.ndarray) -> Tuple[torch.Tensor, ...]:
        """Convert a numpy batch to device tensors."""
        if len(indices) == 0:
            return None, None, None
        h = torch.tensor(indices[:, 0], dtype=torch.long, device=self.device)
        r = torch.tensor(indices[:, 1], dtype=torch.long, device=self.device)
        t = torch.tensor(indices[:, 2], dtype=torch.long, device=self.device)
        return h, r, t

    def _train_epoch_nary(self) -> float:
        """Cross-entropy training over all entities for n-ary models (GRAN etc.).

        For each training statement, the model produces a distribution over all
        entities for the masked object position; loss is cross-entropy against
        the gold tail with label smoothing (Wang et al. 2021, Eq. 5).
        """
        train_data = self.dataset.train
        idx = np.arange(len(train_data))
        np.random.shuffle(idx)
        train_data = train_data[idx]

        total_loss = 0.0
        n_batches = 0
        bs = self.config["batch_size"]
        eps = self.config.get("label_smoothing", 0.1)

        for i in range(0, len(train_data), bs):
            batch = train_data[i:i + bs]
            if len(batch) < 2:
                continue
            stmt = torch.as_tensor(batch, dtype=torch.long, device=self.device)
            gold = stmt[:, 2].clone()          # object position is the target

            logits = self.model.score_nary(stmt)   # (B, n_entities)
            loss = F.cross_entropy(logits, gold, label_smoothing=eps)

            self.optimiser.zero_grad()
            loss.backward()
            self.optimiser.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(1, n_batches)

    def train_epoch(self) -> float:
        """Run one training epoch and return the average loss."""
        self.current_epoch += 1 
        self.model.train()
        train_data = self.dataset.train
        
        if len(train_data) == 0:
            return 0.0

        # ── N-ary / hyper-relational models (GRAN, StarE-decoder family) ──
        # These predict a masked target over ALL entities and train with
        # cross-entropy + label smoothing (paper Eq. 5), not BCE-over-negatives.
        # Detected by the presence of score_nary AND a statement-shaped dataset.
        if hasattr(self.model, "score_nary") and \
                getattr(self.dataset, "max_qpairs", None) is not None:
            return self._train_epoch_nary()

        np.random.shuffle(train_data)

        total_loss = 0.0
        n_batches = 0
        bs = self.config["batch_size"]
        k_neg = self.config["k_neg"]

        for i in range(0, len(train_data), bs):
            batch = train_data[i:i + bs]
            if len(batch) < 2:
                continue

            h, r, t = self._get_batch(batch)
            
            # Get positive scores
            if hasattr(self.model, 'score'):
                pos_scores = self.model.score(h, r, t)
            else:
                pos_scores = self.model(h, r, t)

            # Generate negatives
            neg_batch = self.dataset.get_negative_samples(batch, k_neg)
            if len(neg_batch) == 0:
                continue
                
            nh, nr, nt = self._get_batch(neg_batch)
            if hasattr(self.model, 'score'):
                neg_scores = self.model.score(nh, nr, nt)
            else:
                neg_scores = self.model(nh, nr, nt)
            '''
            print ("Testing for Tucker")

            print(
                f"pos mean={pos_scores.mean().item():.6f} "
                f"neg mean={neg_scores.mean().item():.6f}"
            )
            '''            
            loss = self.loss_fn(pos_scores, neg_scores)

            self.optimiser.zero_grad()
            loss.backward()
            '''
            print ("Testing for Tucker problems")
            for name, p in self.model.named_parameters():
                if p.grad is not None:
                    print(name, p.grad.norm().item())
                    break
            print(
                "W grad:",
                self.model.W.grad.norm().item()
            )
            '''
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimiser.step()

            total_loss += loss.item()
            # Debug: print gradients
            '''
            if self.current_epoch % 10 == 0:
                total_grad = 0
                for p in self.model.parameters():
                    if p.grad is not None:
                        total_grad += p.grad.norm().item()
                print(f"  Total gradient norm: {total_grad:.6f}")
            '''
            n_batches += 1

        return total_loss / max(n_batches, 1)

    def train_and_evaluate(self, verbose: bool = True) -> Dict:
        """
        Full training loop with early stopping and final evaluation.

        Returns:
            Dictionary containing all metrics plus timing information.
        """
        best_val_mrr = 0.0
        best_state = None
        patience_counter = 0
        start_epoch = 1
        prev_train_time = 0.0
        train_start = time.time()
        model_name = self.model.__class__.__name__

        # ---- resume from a mid-training checkpoint if one exists ----
        # A checkpoint lets a run that was killed (e.g. by a wall-clock timeout)
        # pick up from the last saved epoch instead of restarting from scratch.
        # This is what makes long datasets like YAGO3-10 survivable under a
        # per-experiment timeout: each retry continues, it does not restart.
        ckpt_path = self.config.get("checkpoint_path")
        if ckpt_path and os.path.exists(ckpt_path):
            try:
                ck = torch.load(ckpt_path, map_location=self.device,
                                weights_only=False)
                # Reject checkpoints written by an incompatible code version:
                # resuming stale weights (e.g. pre-init-fix) resurrects old bugs.
                ck_ver = ck.get("ckpt_version", 1)
                if ck_ver != CKPT_VERSION:
                    if verbose:
                        print(f"\n  [resume] ignoring stale checkpoint "
                              f"(version {ck_ver} != {CKPT_VERSION}); "
                              f"starting fresh under current code.")
                    try:
                        os.remove(ckpt_path)   # purge the poison so it can't recur
                    except OSError:
                        pass
                    raise _StaleCheckpoint()
                self.model.load_state_dict(ck["model_state"])
                self.optimiser.load_state_dict(ck["optim_state"])
                if ck.get("sched_state") is not None:
                    self.scheduler.load_state_dict(ck["sched_state"])
                start_epoch = ck["epoch"] + 1
                best_val_mrr = ck.get("best_val_mrr", 0.0)
                best_state = ck.get("best_state")
                patience_counter = ck.get("patience_counter", 0)
                prev_train_time = ck.get("train_time", 0.0)
                # restore RNG so the continued run is deterministic
                if ck.get("torch_rng") is not None:
                    torch.set_rng_state(ck["torch_rng"].cpu())
                if ck.get("np_rng") is not None:
                    np.random.set_state(ck["np_rng"])
                if verbose:
                    print(f"\n  [resume] {model_name} on {self.dataset.name}: "
                          f"continuing from epoch {start_epoch} "
                          f"(best Val MRR so far {best_val_mrr:.4f})")
            except _StaleCheckpoint:
                start_epoch = 1
            except Exception as e:
                if verbose:
                    print(f"  [resume] checkpoint unreadable ({e}); "
                          f"starting fresh.")
                start_epoch = 1

        if verbose and start_epoch == 1:
            print(f"\n  Training {model_name} on {self.dataset.name} | "
                  f"device={self.device} | dim={self.config['dim']}")

        def _save_checkpoint(epoch):
            """Persist enough state to resume training from the next epoch.

            Best-effort: a checkpoint is only an optimisation for resuming after a
            timeout/kill. If the write fails (e.g. a Google-Drive FUSE mount that
            refuses torch.save / os.replace), we must NOT crash the seed — the
            training itself is fine and the result will still be produced.
            """
            if not ckpt_path:
                return
            try:
                tmp = ckpt_path + ".tmp"
                torch.save({
                    "ckpt_version": CKPT_VERSION,
                    "epoch": epoch,
                    "model_state": self.model.state_dict(),
                    "optim_state": self.optimiser.state_dict(),
                    "sched_state": self.scheduler.state_dict(),
                    "best_val_mrr": best_val_mrr,
                    "best_state": best_state,
                    "patience_counter": patience_counter,
                    "train_time": prev_train_time + (time.time() - train_start),
                    "torch_rng": torch.get_rng_state(),
                    "np_rng": np.random.get_state(),
                }, tmp)
                os.replace(tmp, ckpt_path)   # atomic on local disk
            except Exception as e:
                print(f"  [checkpoint] save skipped (non-fatal): "
                      f"{type(e).__name__}: {e}")

        ckpt_every = self.config.get("checkpoint_every", 10)

        for epoch in range(start_epoch, self.config["n_epochs"] + 1):
            loss = self.train_epoch()

            # Validate every `eval_every` epochs (default 20). Less frequent
            # validation cuts wall-clock time on large datasets substantially,
            # since each validation scores all valid triples against all
            # entities; the loss is typically flat well before early-stop, so
            # this rarely changes the stopping point.
            eval_every = self.config.get("eval_every", 20)
            if epoch % eval_every == 0:
                eval_batch = 16 if model_name in ["LPBERT"] \
                    else self.config["eval_batch"]
                # Cap validation-set size on large datasets to keep each check
                # affordable. 0 = no cap (default). Test evaluation below is
                # never capped. Only bites when valid has more rows than the cap.
                val_cap = self.config.get("max_val_triples", 0)
                try:
                    val_results = self.evaluator(
                        self.model, self.dataset, split="valid",
                        batch_size=eval_batch, device=self.device,
                        max_eval_triples=val_cap,
                    )
                except TypeError:
                    # n-ary evaluator may not accept max_eval_triples; fall back.
                    val_results = self.evaluator(
                        self.model, self.dataset, split="valid",
                        batch_size=eval_batch, device=self.device
                    )
                val_mrr = val_results["mrr"]
                self.scheduler.step(1 - val_mrr)

                if verbose:
                    print(f"    Epoch {epoch:3d} | Loss: {loss:.4f} | "
                          f"Val MRR: {val_mrr:.4f}")

                if val_mrr > best_val_mrr:
                    best_val_mrr = val_mrr
                    best_state = {k: v.detach().cpu().clone() for k, v in
                                  self.model.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1
                    # patience is expressed in epochs; convert to number of
                    # validation checks given the eval cadence.
                    max_checks = max(1, self.config["patience"] // eval_every)
                    if patience_counter >= max_checks:
                        if verbose:
                            print(f"    Early stopping at epoch {epoch}.")
                        _save_checkpoint(epoch)
                        break

            # Periodic mid-training checkpoint (independent of the validation
            # cadence) so a timeout loses at most `checkpoint_every` epochs.
            if ckpt_every and epoch % ckpt_every == 0:
                _save_checkpoint(epoch)

        training_time = prev_train_time + (time.time() - train_start)

        # Restore best model
        if best_state is not None:
            self.model.load_state_dict(best_state)

        # Final test evaluation with memory profiling
        test_batch = 16 if model_name in ["LPBERT"] \
            else self.config["eval_batch"]
        tracemalloc.start()
        test_results = self.evaluator(
            self.model, self.dataset, split="test",
            batch_size=test_batch, device=self.device
        )
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Count parameters
        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        results = {
            "model":            self.model.__class__.__name__,
            "dataset":          self.dataset.name,
            "mrr":              test_results["mrr"],
            "hits@1":           test_results["hits@1"],
            "hits@3":           test_results["hits@3"],
            "hits@10":          test_results["hits@10"],
            "inference_ms":     test_results["inference_ms"],
            "training_time_s":  round(training_time, 2),
            "memory_mb":        round(peak_mem / 1e6, 2),
            "n_parameters":     n_params,
            "n_entities":       self.dataset.n_entities,
            "n_relations":      self.dataset.n_relations,
            "dim":              self.config["dim"],
        }

        if verbose:
            print(f"\n  Results for {results['model']} on {results['dataset']}:")
            print(f"    MRR={results['mrr']:.4f} | "
                  f"Hits@1={results['hits@1']:.4f} | "
                  f"Hits@10={results['hits@10']:.4f} | "
                  f"Train={results['training_time_s']:.1f}s | "
                  f"Infer={results['inference_ms']:.2f}ms")

        # Cell finished cleanly: remove its checkpoint so a future re-run does
        # not resume a completed experiment from a stale mid-training state.
        if ckpt_path and os.path.exists(ckpt_path):
            try:
                os.remove(ckpt_path)
            except OSError:
                pass

        return results


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: HYPERPARAMETER OPTIMISATION (Optuna)
# ─────────────────────────────────────────────────────────────────────────────

def optimise_hyperparams(model_name: str, dataset: KGDataset,
                         n_trials: int = 10, n_epochs: int = 30) -> Dict:
    """
    Run Optuna hyperparameter optimisation for a given model and dataset.

    The search space covers embedding dimension, learning rate, dropout,
    and loss type. The objective is maximising validation MRR.

    Args:
        model_name: Model name string (see MODEL_REGISTRY).
        dataset: KGDataset wrapper.
        n_trials: Number of Optuna trials.
        n_epochs: Epochs per trial (reduced for speed).

    Returns:
        Best hyperparameter configuration dictionary.
    """
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        print("Optuna not installed. Returning default config.")
        return DEFAULT_CONFIG.copy()

    from models.kg_models import get_model

    def objective(trial):
        dim = trial.suggest_categorical("dim", [50, 100, 150, 200])
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        dropout = trial.suggest_float("dropout", 0.1, 0.5)
        loss_type = trial.suggest_categorical("loss_type",
                                              ["bce", "margin", "softmax"])
        weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)

        config = {
            **DEFAULT_CONFIG,
            "dim": dim, "lr": lr, "dropout": dropout,
            "loss_type": loss_type, "weight_decay": weight_decay,
            "n_epochs": n_epochs, "patience": n_epochs,
        }

        model = get_model(model_name, dataset.n_entities,
                          dataset.n_relations, dim=dim, dropout=dropout)
        trainer = Trainer(model, dataset, config)
        trainer.train_epoch()  # Quick single epoch for speed

        val_results = evaluate(model, dataset, split="valid",
                               batch_size=config["eval_batch"],
                               device=get_device())
        return val_results["mrr"]

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_params
    print(f"  Best config for {model_name}: {best}")
    return {**DEFAULT_CONFIG, **best}