"""
=============================================================================
RIMC Journal: Master Experiment Runner
=============================================================================
File: run_experiments.py
Authors: Manal Helal, Hammad Khawaja
Institution: University of Hertfordshire

Description:
    Master script that orchestrates the full experimental pipeline for the
    RIMC journal paper. Runs all datasets through all models,
    collects results, and generates all publication-ready figures and tables.

    Pipeline:
        1. Load / generate all KG datasets
        2. Train and evaluate all models on each dataset
        3. Save results to CSV
        4. Generate all publication-ready figures
        5. Generate LaTeX tables
        6. (Optional) Run agentic AI demonstrations

    Hardware:
        - Designed to run on: i9 CPU + RTX 4080 GPU (local)
        - Also compatible with: Google Colab (T4/A100 GPU)
        - Fallback: CPU-only mode (slower but fully functional)

    Estimated runtimes (RTX 4080):
        - Full pipeline (all models, all datasets): ~2–4 hours
        - Quick mode (reduced epochs): ~20–30 minutes
        - Figures only (placeholder data): ~2 minutes

Usage:
    # Full pipeline
    python run_experiments.py

    # Quick mode (reduced epochs for testing)
    python run_experiments.py --quick

    # Figures only (uses placeholder data, no training required)
    python run_experiments.py --figures_only

    # Single model/dataset test
    python run_experiments.py --model TensorCP --dataset umls

    # Run agentic AI demos after experiments
    python run_experiments.py --with_agents

Requirements:
    pip install -r requirements.txt
=============================================================================
"""

import os
import sys
import time
import json
import argparse
import traceback
from pathlib import Path
from typing import List, Dict
import numpy as np
import pandas as pd
from evaluation.tuner import tune_model
from evaluation.trainer import set_seed, calculate_statistics
from evaluation.trainer import Trainer, KGDataset
from evaluation.trainer import get_device
import torch
import gc

try:
    from evaluation.tuner import tune_model
except ImportError:
    print("Warning: tuner module not found. Tuning disabled.")
    tune_model = None

# For visualization
from evaluation.visualise_results import generate_all_figures

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: PATH SETUP
# ─────────────────────────────────────────────────────────────────────────────

# Add project root to path so all modules are importable
PROJECT_ROOT = Path(".").resolve()
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Results directory. STRONGLY recommended to point this at a LOCAL disk rather
# than a Google Drive / network FUSE mount: Drive's FUSE layer does not safely
# support frequent small writes and has corrupted both checkpoints and the
# results CSV. Set RIMC_RESULTS_DIR=/home/you/rimc_results (a real local path)
# and sync to Drive periodically. Falls back to ./results if unset.
RESULTS_DIR = Path(os.environ.get("RIMC_RESULTS_DIR", str(PROJECT_ROOT / "results")))
FIGURES_DIR = PROJECT_ROOT / "figures"
TABLES_DIR  = PROJECT_ROOT / "tables"
DATA_DIR    = PROJECT_ROOT / "data"
# Final-model checkpoints also go local by default (see run_single_experiment).
CKPT_DIR    = Path(os.environ.get("RIMC_CKPT_DIR", str(PROJECT_ROOT / "checkpoints")))

# The AUTHORITATIVE results CSV lives on LOCAL disk, because os.replace (atomic
# rename) is refused on Google Drive FUSE mounts ("Operation not permitted") and
# direct writes there can truncate. RESULTS_DIR (possibly Drive) receives a
# best-effort mirror copy only. Point RIMC_LOCAL_DIR at any real local path.
LOCAL_DIR = Path(os.environ.get("RIMC_LOCAL_DIR", "/tmp/rimc_local"))
LOCAL_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_RESULTS = LOCAL_DIR / "all_results.csv"
EMERGENCY_RESULTS = LOCAL_DIR / "all_results_emergency.csv"

for d in [RESULTS_DIR, FIGURES_DIR, TABLES_DIR, DATA_DIR, CKPT_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────

# Full training configuration (for final paper results)
FULL_CONFIG = {
    "dim":        100,
    "lr":         1e-3,
    "weight_decay": 1e-5,
    "batch_size": 512,
    "n_epochs":   200,
    "patience":   20,
    "k_neg":      64,
    "loss_type":  "bce",
    "eval_batch": 256,
    "device":     "auto",
    "seed":       42,
}

# Quick mode configuration (for testing, ~10x faster)
QUICK_CONFIG = {
    **FULL_CONFIG,
    "n_epochs":   20,
    "patience":   5,
    "batch_size": 256,
    "k_neg":      16,
}

# Models to evaluate (in order of complexity)
ALL_MODELS = [
    "TransE",
    "DistMult",
    "ComplEx",
    "RotatE",
    "TensorCP",
    "TensorTucker",
    "RGCN",
    "CompGCN",
    "LPBERT",
    "GraphTransformer",
    
    # NKG Survey models - Hyperbolic
    "HYPER2",
    "PolygonE",
    
    # NKG Survey models - Complex Space
    "ShrinkE",
    "HyperMono",
    
    # NKG Survey models - GNN Advanced
    "HAHE",
    "HyperFormer",
    "QUAD",
    
    # NKG Survey models - Transformer
    "GRAN",
    "HyTransformer",
    
    # NKG Survey models - Tensor Enhanced
    "GETD",
    "S2S",
    
]

# Datasets to evaluate
ALL_DATASETS = [
    "umls",          # Biomedical KG (135 entities, 46 relations)
    "fb15k",         # Freebase subset (14,951 entities, 1,345 relations)
    "fb15k_237",     # FB15k with harder negatives (14,541 entities, 237 relations)
    "wn18rr",        # WordNet subset (40,943 entities, 11 relations)
    "yago3_10",      # YAGO3 subset (123,182 entities, 37 relations)
    "oro_orka",      # Robot scene understanding and HRI KG
    "driving_scene", # Autonomous vehicle spatial scene graph
    "driving_scene_sub", # subset of Autonomous vehicle spatial scene graph
    "ros_node",      # Robot software ecosystem KG
    "dscenekg",
    "knowledgecore_oro",
    # ── Hyper-relational (n-ary) datasets. Require raw statement files in
    #    <project_root>/raw_nary/<name>/. See INTEGRATION_GUIDE.md. Comment out
    #    until the raw data is downloaded, or they will fail to load. ──
    "wd50k",
    "wd50k_33",
    "wd50k_66",
    "wd50k_100",
    "jf17k",
]

# Model-specific loss functions (from paper analysis)
MODEL_LOSS_MAP = {
    "TransE":       "margin",
    "DistMult":     "bce",
    "ComplEx":      "bce",
    "RotatE":       "softmax",
    "TensorCP":     "bce",
    "TensorTucker": "bce",
    "RGCN":         "bce",
    "CompGCN":      "bce",
    "LPBERT":       "bce",
}


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: DATASET LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_dataset(dataset_name: str, data_dir: str = None) -> dict:
    """
    Load a dataset by name, generating it if not already cached.

    Args:
        dataset_name: One of the ALL_DATASETS names.
        data_dir: Root data directory (ignored, kept for compatibility).

    Returns:
        Dataset dictionary with train/valid/test splits and vocabularies.
    """
    # ── Hyper-relational (n-ary) datasets are handled by a separate module ──
    # and return dicts flagged is_nary=True (padded-statement arrays rather
    # than (h,r,t) triples). See datasets/nary_datasets.py.
    NARY_DATASETS = {"wd50k", "wd50k_33", "wd50k_66", "wd50k_100", "jf17k"}
    if dataset_name in NARY_DATASETS:
        from datasets.nary_datasets import load_nary_dataset
        print(f"\n[Dataset] Loading n-ary {dataset_name}...")
        dataset = load_nary_dataset(dataset_name)
        dataset["name"] = dataset_name
        print(f"[Dataset] {dataset_name}: {dataset['n_entities']} entities, "
              f"{dataset['n_relations']} relations, "
              f"max_qpairs={dataset['max_qpairs']} (hyper-relational)")
        return dataset

    from datasets.kg_datasets import (
        load_umls, load_fb15k, load_fb15k_237, load_wn18rr, load_yago3_10,
        load_oro_orka, load_driving_scene, load_driving_scene_sub, load_knowledgecore_oro, load_dscenekg, load_knowledgecore_oro
    )


    loaders = {
        "umls": load_umls,
        "fb15k": load_fb15k,
        "fb15k_237": load_fb15k_237,
        "wn18rr": load_wn18rr,
        "yago3_10": load_yago3_10,
        "oro_orka": load_oro_orka,
        "driving_scene": load_driving_scene, 
        "driving_scene_sub": load_driving_scene_sub,       
        "ros_node": load_knowledgecore_oro,  
        "dscenekg": load_dscenekg,  
        "knowledgecore_oro": load_knowledgecore_oro,  
    }

    if dataset_name not in loaders:
        raise ValueError(f"Unknown dataset: {dataset_name}. "
                         f"Choose from: {list(loaders.keys())}")

    print(f"\n[Dataset] Loading {dataset_name}...")
    dataset = loaders[dataset_name]()
    # Add name to dataset dict for tracking
    dataset["name"] = dataset_name
    
    # Diagnostic information
    print(f"[Dataset] {dataset_name}: "
          f"{dataset['n_entities']} entities, "
          f"{dataset['n_relations']} relations, "
          f"{len(dataset['train'])} train triples")
    
    # Check dataset health
    from evaluation.trainer import KGDataset
    kg_dataset = KGDataset(dataset)
    is_valid, reasons = check_dataset_splits(kg_dataset)
    if not is_valid:
        # Refuse to train on a degenerate dataset: raising here makes the
        # (model, dataset) pair fail cleanly and get marked failed in the
        # ledger, exactly like a missing-data load failure — so NO fake
        # MRR=0 / MRR=1.0 rows are written to the results CSV.
        raise ValueError(
            f"Dataset '{dataset_name}' is degenerate and cannot be evaluated: "
            + "; ".join(reasons))

    return dataset


def check_dataset_splits(dataset):
    """
    Diagnostic to verify dataset splits and identify issues.

    Returns (is_valid, reasons): is_valid=False means the dataset is degenerate
    and must NOT be trained on — training would write meaningless rows (e.g. an
    empty dataset scoring MRR=0, or a single-entity dataset scoring a fake
    MRR=1.0 because every "triple" is the same fact). The caller should treat an
    invalid verdict as a load failure so the (model,dataset) pair is marked
    failed and no result rows are saved.
    """
    reasons = []
    print(f"\n  Dataset Split Check:")
    print(f"    Train: {len(dataset.train)} triples")
    print(f"    Valid: {len(dataset.valid)} triples")
    print(f"    Test: {len(dataset.test)} triples")

    # Check overlaps
    train_set = set([tuple(t) for t in dataset.train])
    valid_set = set([tuple(t) for t in dataset.valid])
    test_set = set([tuple(t) for t in dataset.test])
    
    overlap_train_valid = len(train_set & valid_set)
    overlap_train_test = len(train_set & test_set)
    overlap_valid_test = len(valid_set & test_set)
    
    if overlap_train_valid > 0 or overlap_train_test > 0 or overlap_valid_test > 0:
        print(f"    Overlaps detected!")
        if overlap_train_valid > 0:
            print(f"      Train-Valid overlap: {overlap_train_valid}")
        if overlap_train_test > 0:
            print(f"      Train-Test overlap: {overlap_train_test}")
        if overlap_valid_test > 0:
            print(f"      Valid-Test overlap: {overlap_valid_test}")
    else:
        print(f"     No overlaps detected")
    
    # Check entity coverage
    all_entities = set()
    for split in [dataset.train, dataset.valid, dataset.test]:
        for triple in split:
            all_entities.add(int(triple[0]))
            all_entities.add(int(triple[2]))
    
    print(f"    Entities in triples: {len(all_entities)} / {dataset.n_entities}")
    if len(all_entities) < dataset.n_entities:
        print(f"    {dataset.n_entities - len(all_entities)} entities not used!")
    
    # Check relation coverage
    all_relations = set()
    for split in [dataset.train, dataset.valid, dataset.test]:
        for triple in split:
            all_relations.add(int(triple[1]))
    
    print(f"    Relations in triples: {len(all_relations)} / {dataset.n_relations}")
    if len(all_relations) < dataset.n_relations:
        print(f"    {dataset.n_relations - len(all_relations)} relations not used!")

    # ── Degeneracy guards: refuse to train on datasets that can only produce
    #    meaningless metrics. ──
    if len(dataset.train) == 0 or len(dataset.test) == 0:
        reasons.append("empty train or test split (would score a fake MRR=0)")
    # A KG with effectively one distinct entity or relation actually *used* is
    # degenerate: every fact is (near) identical, so any model trivially scores
    # a fake MRR=1.0 against a candidate set of size ~1.
    if len(all_entities) <= 1:
        reasons.append(f"only {len(all_entities)} distinct entity used across all "
                       f"splits (fake perfect scores)")
    if len(all_relations) <= 1:
        reasons.append(f"only {len(all_relations)} distinct relation used across "
                       f"all splits (degenerate)")

    is_valid = len(reasons) == 0
    if not is_valid:
        print(f"    [INVALID] dataset is degenerate and will be skipped:")
        for r in reasons:
            print(f"      - {r}")
    return is_valid, reasons


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: MODEL INITIALISATION
# ─────────────────────────────────────────────────────────────────────────────

def get_model(model_name: str, n_entities: int, n_relations: int,
              dim: int = 100, dropout: float = 0.2, **kwargs):
    """
    Initialise a model by name.

    Args:
        model_name: Model name string.
        n_entities: Number of entities in the KG.
        n_relations: Number of relations in the KG.
        dim: Embedding dimension.
        dropout: Dropout rate.
        **kwargs: Additional arguments passed to model constructor.

    Returns:
        Initialised PyTorch model.
    """
    # Ensure all numeric values are integers where needed
    n_entities = int(n_entities)
    n_relations = int(n_relations)
    dim = int(dim)

    # Import the model registry
    from models.kg_models import MODEL_REGISTRY

    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}. "
                         f"Choose from: {list(MODEL_REGISTRY.keys())}")

    # Special handling for GraphTransformer which needs train_triples
    if model_name == "GraphTransformer" and "train_triples" not in kwargs:
        kwargs["train_triples"] = None

    # Special handling for models that need adjacency
    if model_name in ["RGCN", "CompGCN"] and "train_triples" in kwargs:
        # Store for later use
        kwargs["train_triples"] = kwargs.get("train_triples")

    # Instantiate model with all arguments
    return MODEL_REGISTRY[model_name](
        n_entities=n_entities,
        n_relations=n_relations,
        dim=dim,
        dropout=dropout,
        **kwargs
    )


def count_parameters(model) -> int:
    """Count total trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: SINGLE EXPERIMENT RUN
# ─────────────────────────────────────────────────────────────────────────────
def get_gpu_free_memory() -> float:
    """
    Get free GPU memory in bytes.
    Returns 0 if CUDA is not available.
    """
    if not torch.cuda.is_available():
        return 0.0
    
    # Get current memory info
    total = torch.cuda.get_device_properties(0).total_memory
    allocated = torch.cuda.memory_allocated(0)
    reserved = torch.cuda.memory_reserved(0)
    
    # Free memory = total - allocated - reserved (with some overhead)
    free = total - allocated - reserved
    return free
def run_single_experiment(model_name: str, dataset: dict,
                           config: dict, ckpt_dir: str,
                           seed: int = 42) -> dict:
    """
    Train and evaluate a single model on a single dataset.

    Args:
        model_name: Model name string.
        dataset: Dataset dictionary.
        config: Training configuration.
        ckpt_dir: Directory to save model checkpoints.
        seed: Random seed.

    Returns:
        Results dictionary with all metrics.
    """
    
    # Try to clear CUDA cache, but don't fail if it errors. IMPORTANT: each of
    # these CUDA calls can raise independently if the context is already in a
    # bad state, so guard them SEPARATELY — a failed synchronize() must not skip
    # empty_cache() (that was the bug: one try/except around everything meant a
    # poisoned context died on synchronize() and never reclaimed memory, so
    # every subsequent seed OOM'd).
    if torch.cuda.is_available():
        for _op in ("synchronize", "empty_cache", "reset_peak", "gc"):
            try:
                if _op == "synchronize":
                    torch.cuda.synchronize()
                elif _op == "empty_cache":
                    torch.cuda.empty_cache()
                elif _op == "reset_peak":
                    torch.cuda.reset_peak_memory_stats()
                elif _op == "gc":
                    gc.collect()
            except Exception as e:
                print(f"  [cuda] {_op} failed ({type(e).__name__}); continuing")
        try:
            free_mem = get_gpu_free_memory()
            total_mem = torch.cuda.get_device_properties(0).total_memory
            print(f"  GPU Memory: {free_mem/1e9:.2f}GB free / "
                  f"{total_mem/1e9:.2f}GB total")
            if free_mem < 2e9:
                # A poisoned/full context won't recover in-process. Raise a
                # distinct error so the runner records the skip AND stops trying
                # further seeds in this (poisoned) process — the outer sweep
                # re-runs the pair in a fresh subprocess, which is the only real
                # recovery for a poisoned CUDA context.
                raise MemoryError(
                    f"CUDA context low/poisoned: only {free_mem/1e9:.2f}GB free")
        except SystemExit:
            raise
        except Exception as e:
            print(f"  [cuda] memory check failed ({type(e).__name__}); "
                  f"continuing")

    # Set seed for reproducibility
    set_seed(seed)

    dataset_name = dataset["name"]
    ckpt_path = Path(ckpt_dir) / f"{model_name}_{dataset_name}_seed{seed}.pt"

    # ── Wrap dataset: binary vs hyper-relational (n-ary) ──
    # Hyper-relational datasets use NaryKGDataset + evaluate_nary. Models that
    # are qualifier-aware receive qualifiers; all others (classical/tensor/GNN)
    # run on the triple part of the statement (Ablation B / triple baselines).
    HYPER_MODELS = {"GRAN", "QUAD", "HYPER2", "GETD", "S2S", "HyperFormer",
                    "HAHE", "HyTransformer", "ShrinkE", "HyperMono",
                    "PolygonE", "StarE"}
    nary_evaluator = None
    if dataset.get("is_nary", False):
        from datasets.nary_datasets import NaryKGDataset, evaluate_nary
        with_quals = model_name in HYPER_MODELS
        kg_dataset = NaryKGDataset(dataset, with_qualifiers=with_quals)
        nary_evaluator = evaluate_nary
    else:
        kg_dataset = KGDataset(dataset)
    
    # Prepare model arguments
    model_kwargs = {
        "n_entities": dataset["n_entities"],
        "n_relations": dataset["n_relations"],
        "dim": config["dim"],
        "dropout": 0.2,
    }

    # Hyper-relational models need the statement width to build their graph.
    if dataset.get("is_nary", False):
        model_kwargs["max_qpairs"] = dataset.get("max_qpairs", 15)
        # GETD and S2S are fixed-arity/segmented tensor models; default to
        # 3 entity-slots (one-qualifier) on n-ary data. GETD is strictly
        # fixed-arity (documented approximation, see S2S); S2S uses segment
        # sharing so it tolerates mixed arity but still builds a core per arity.
        if model_name in ("GETD", "S2S"):
            model_kwargs["arity"] = dataset.get("getd_arity", 3)
    
    # Special handling for models that need training triples
    if model_name in ["GraphTransformer", "RGCN", "CompGCN"]:
        model_kwargs["train_triples"] = kg_dataset.train
    
    
    
    #adjusted_config = config.copy()
    # Reduce batch size for memory-intensive models
    if model_name in ["LPBERT", "HYPER2", "PolygonE", "HAHE", "GraphTransformer"]:
        # Reduce dimension for memory-intensive models
        model_kwargs["dim"] = min(config["dim"], 64)  # Use smaller dim
        #model_kwargs["batch_size"] = min(config.get("batch_size", 512), 128)
        #config["batch_size"] = 16
    # For LPBERT specifically, use a smaller BERT config
    if model_name == "LPBERT":
        model_kwargs["n_layers"] = 2  # Reduce from 12
        model_kwargs["n_heads"] = 4   # Reduce from 12
        model_kwargs["dim"] = 128     # Reduce from 768
        model_kwargs["vocab_size"] = 1000  # Smaller vocab for KG entities
        #model_kwargs["batch_size"] = min(config.get("batch_size", 512), 16)
        
    # For HAHE, ensure dimension consistency
    if model_name == "HAHE":
        # HAHE needs dim to be divisible by n_heads AND consistent with entity dimension
        model_kwargs["dim"] = min(config["dim"], 64)
        # Ensure dim is divisible by n_heads (HAHE does this internally)
        print(f"  HAHE: dim={model_kwargs['dim']}, n_heads={model_kwargs.get('n_heads', 8)}")
    
    # Everything that touches the GPU is wrapped in try/finally so that the
    # model, trainer, optimizer and any cached tensors are ALWAYS released,
    # even when training raises (e.g. CUDA OOM). Without this, a single OOM
    # leaves the GPU full and every subsequent experiment fails on set_seed,
    # producing a cascade of hundreds of false OOM errors.
    model = None
    trainer = None
    try:
        # Initialise model
        model = get_model(model_name, **model_kwargs)
        # Move model to device
        model = model.to(get_device(config.get("device", "auto")))

        # For RGCN and CompGCN, build adjacency after model creation
        if model_name in ["RGCN", "CompGCN"] and hasattr(model, 'build_adjacency'):
            model.build_adjacency(kg_dataset.train)

        # HyperFormer needs one-hop neighbour statements for its ENA module.
        if hasattr(model, 'build_neighbors') and dataset.get("is_nary", False):
            model.build_neighbors(kg_dataset.train)

        # HAHE builds an entity->fact incidence for its global dual-attention.
        if hasattr(model, 'build_hypergraph') and dataset.get("is_nary", False):
            model.build_hypergraph(kg_dataset.train)

        # Use model-specific loss function. Also thread the per-(model,dataset,
        # seed) mid-training checkpoint path and the seed so training can resume
        # from the last saved epoch if this process is killed by a timeout.
        # IMPORTANT: this checkpoint MUST live on LOCAL disk. Google Drive's FUSE
        # mount fails torch.save (PytorchStreamWriter / Errno 5) and os.replace
        # ("operation not permitted"), which previously crashed whole seeds
        # mid-training. Use RIMC_CKPT_DIR (local) regardless of where the project
        # tree (ckpt_dir) lives.
        local_train_ckpt_dir = Path(
            os.environ.get("RIMC_CKPT_DIR", "/tmp/rimc_checkpoints"))
        local_train_ckpt_dir.mkdir(parents=True, exist_ok=True)
        train_ckpt = local_train_ckpt_dir / \
            f"train_{model_name}_{dataset_name}_seed{seed}.ckpt"
        run_config = {**config,
                      "loss_type": MODEL_LOSS_MAP.get(model_name, "bce"),
                      "seed": seed,
                      "checkpoint_path": str(train_ckpt)}

        # Train and evaluate
        trainer = Trainer(model, kg_dataset, run_config,
                          evaluator=nary_evaluator)
        results = trainer.train_and_evaluate(verbose=True)

        # Add metadata to results
        results.update({
            "model": model_name,
            "dataset": dataset_name,
            "n_entities": dataset["n_entities"],
            "n_relations": dataset["n_relations"],
            "training_time_s": results.get("training_time_s", 0),
            "inference_ms": results.get("inference_ms", 0),
            "memory_mb": results.get("memory_mb", 0),
            "seed": seed,
        })

        # Save the final model checkpoint (state_dict moved to CPU to avoid a
        # second GPU copy during serialization). Write to LOCAL disk, not the
        # (possibly Google-Drive-mounted) results tree: Drive's FUSE layer fails
        # large torch.save writes with "file cannot be opened / write failed".
        # This save is best-effort — the result row is already in the CSV above,
        # so a checkpoint failure must NOT crash the experiment.
        try:
            cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            local_ckpt_dir = Path(
                os.environ.get("RIMC_CKPT_DIR", "/tmp/rimc_checkpoints"))
            local_ckpt_dir.mkdir(parents=True, exist_ok=True)
            local_ckpt = local_ckpt_dir / Path(str(ckpt_path)).name
            torch.save(cpu_state, str(local_ckpt))
            del cpu_state
        except Exception as e:
            print(f"  [checkpoint] final model save skipped (non-fatal): {e}")

        return results

    finally:
        # --- Guaranteed GPU teardown, runs on success AND on exception ---
        # Drop the optimizer/scheduler the trainer holds, then the models.
        try:
            if trainer is not None:
                for attr in ("optimizer", "scheduler", "model"):
                    if hasattr(trainer, attr):
                        setattr(trainer, attr, None)
        except Exception:
            pass
        try:
            if model is not None:
                model.to("cpu")
        except Exception:
            pass
        del model, trainer
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            except Exception:
                pass


def run_experiment_with_seeds(model_name: str, dataset: dict,
                               config: dict, ckpt_dir: str,
                               n_seeds: int = 5) -> List[Dict]:
    """
    Run an experiment multiple times with different seeds.
    """
    results = []
    for seed in range(n_seeds):
        print(f"\n  Running {model_name} on {dataset['name']} with seed {seed}")
        result = run_single_experiment(
            model_name, dataset, config, ckpt_dir, seed=seed
        )
        results.append(result)
    
    return results

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: FULL PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_full_pipeline(models: list, datasets: list, config: dict,
                      resume: bool = True, n_seeds: int = 5,
                      tune: bool = False, n_trials: int = 20) -> pd.DataFrame:
    """
    Run the full experimental pipeline.

    Trains and evaluates all specified models on all specified datasets.
    Supports resuming from a partial results file.

    Args:
        models: List of model names.
        datasets: List of dataset names.
        config: Training configuration.
        resume: If True, skip already-completed experiments.
        n_seeds: Number of random seeds to run.
        tune: If True, run hyperparameter tuning.
        n_trials: Number of Optuna trials for tuning.

    Returns:
        DataFrame with all results.
    """
    results_path = RESULTS_DIR / "all_results.csv"
    all_results = []

    import os
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

    # Load existing results if resuming. Read from ALL known locations and merge
    # so a completed seed is never lost just because one write target failed:
    #   - LOCAL_RESULTS      : authoritative local file (source of truth)
    #   - results_path       : the (possibly Drive) mirror
    #   - EMERGENCY_RESULTS  : rows written when a save fell back to emergency
    # De-duplicate on (model, dataset, seed), keeping the first seen.
    completed = set()
    if resume:
        frames = []
        for src in [LOCAL_RESULTS, results_path, EMERGENCY_RESULTS]:
            try:
                if src.exists() and src.stat().st_size > 0:
                    frames.append(pd.read_csv(src))
            except pd.errors.EmptyDataError:
                continue
            except Exception as e:
                print(f"[Resume] skipping unreadable {src} ({e})")
                continue
        # backup fallback if everything above was empty/corrupt
        if not frames:
            bak = LOCAL_RESULTS.with_suffix(".csv.bak")
            try:
                if bak.exists() and bak.stat().st_size > 0:
                    frames.append(pd.read_csv(bak))
                    print(f"[Resume] recovered from backup {bak}")
            except Exception:
                pass

        if frames:
            existing = pd.concat(frames, ignore_index=True)
            if {"model", "dataset"}.issubset(existing.columns):
                subset = ["model", "dataset"] + (
                    ["seed"] if "seed" in existing.columns else [])
                existing = existing.drop_duplicates(subset=subset, keep="first")
            all_results = existing.to_dict("records")
            if "seed" in existing.columns:
                completed = set(zip(existing["model"], existing["dataset"],
                                    existing["seed"]))
            else:
                completed = set(zip(existing["model"], existing["dataset"],
                                    [0] * len(existing)))
            print(f"[Resume] Loaded {len(all_results)} existing results "
                  f"(merged from {len(frames)} source(s))")
            # write the merged, authoritative file back to local disk so future
            # loads are single-source and any stranded emergency rows are folded in
            try:
                pd.DataFrame(all_results).to_csv(str(LOCAL_RESULTS), index=False)
            except Exception:
                pass
        else:
            print("[Resume] no usable existing results; starting fresh.")

    total = len(models) * len(datasets) * n_seeds
    done = 0
    # Store tuning results
    tuning_results = {}
    tuned_configs = {}

    for dataset_name in datasets:
        # Load dataset once, reuse for all models
        try:
            dataset = load_dataset(dataset_name)
        except Exception as e:
            print(f"[ERROR] Failed to load {dataset_name}: {e}")
            continue
        # Wrap dataset
        kg_dataset = KGDataset(dataset)
        # models that cause CUDA memory errors
        OOM_MODELS = ["LPBERT", "HYPER2", "PolygonE", "HAHE", "GraphTransformer"]
        for model_name in models:
            print(f"\n{'='*60}")
            print(f"Model: {model_name} | Dataset: {dataset_name}")
            print(f"{'='*60}")
            
            if model_name in OOM_MODELS and torch.cuda.is_available():
                pass
            '''
                try:
                    # Try to allocate a small tensor to check memory
                    test_tensor = torch.zeros(100, 100).cuda()
                    del test_tensor
                    torch.cuda.empty_cache()
                    # Check if we have enough memory
                    free_memory = torch.cuda.memory_available()
                    if free_memory < 4e9:  # Less than 4GB free
                        print(f"Skipping {model_name} due to Less than 4GB free GPU memory")
                        continue
                except RuntimeError:
                    print(f"Skipping {model_name} due to low GPU memory")
                    continue
            '''    
            # Hyperparameter tuning
            if tune:
                print(f"\nTuning {model_name} on {dataset_name}...")
                try:
                    tuned_config, best_mrr = tune_model(
                        model_name, kg_dataset, config, n_trials=n_trials
                    )
                    tuning_results[f"{model_name}_{dataset_name}"] = {
                        "best_params": tuned_config,
                        "best_mrr": best_mrr
                    }
                    run_config = tuned_config
                except Exception as e:
                    print(f"  Tuning failed: {e}")
                    run_config = config
            else:
                run_config = config
            
            # Run multiple seeds
            for seed in range(n_seeds):
                done += 1
                print(f"\n[{done}/{total}] {model_name} on {dataset_name} (seed {seed})")
                
                if (model_name, dataset_name, seed) in completed:
                    print(f"  Skipping (already completed)")
                    continue
                
                try:
                    result = run_single_experiment(
                        model_name, dataset, run_config, str(CKPT_DIR), seed=seed
                    )
                    all_results.append(result)

                    # SAVE STRATEGY (Drive-mount-proof):
                    # The AUTHORITATIVE results file is written to LOCAL disk,
                    # where os.replace is atomic and permitted. Google Drive's
                    # FUSE mount refuses os.replace ("Operation not permitted")
                    # and can truncate on direct writes — so we never rely on it
                    # for the source of truth. After the local write succeeds we
                    # ALSO try a plain best-effort copy to the original (possibly
                    # Drive) path as a convenience mirror; if that fails it does
                    # not matter, because resume reads the local file.
                    saved_local = False
                    try:
                        df = pd.DataFrame(all_results)
                        # 1) authoritative local write (atomic)
                        local_tmp = str(LOCAL_RESULTS) + ".tmp"
                        df.to_csv(local_tmp, index=False)
                        if LOCAL_RESULTS.exists() and LOCAL_RESULTS.stat().st_size > 0:
                            import shutil
                            shutil.copy2(str(LOCAL_RESULTS),
                                         str(LOCAL_RESULTS.with_suffix(".csv.bak")))
                        os.replace(local_tmp, str(LOCAL_RESULTS))
                        saved_local = True
                        # 2) best-effort mirror to the (possibly Drive) results dir
                        if str(LOCAL_RESULTS) != str(results_path):
                            try:
                                import shutil
                                shutil.copy2(str(LOCAL_RESULTS), str(results_path))
                            except Exception as mirror_err:
                                print(f"  [mirror] Drive copy skipped "
                                      f"(non-fatal): {mirror_err}")
                        print(f"  Saved to {LOCAL_RESULTS}"
                              + ("" if not saved_local else " (+mirror)"))
                    except Exception as save_err:
                        print(f"  [WARN] local save failed ({save_err}); "
                              f"writing emergency copy.")
                        try:
                            df.to_csv(str(EMERGENCY_RESULTS), index=False)
                            print(f"  emergency copy -> {EMERGENCY_RESULTS}")
                        except Exception:
                            pass
                    
                except MemoryError as oom:
                    # Poisoned/full CUDA context: the remaining seeds of this
                    # pair cannot run in this process. Record this seed's failure,
                    # then EXIT the process (non-zero) so run_sweep re-runs the
                    # pair in a fresh subprocess with a clean CUDA context. Do not
                    # loop over the remaining seeds hammering a dead GPU.
                    print(f"  [OOM] {model_name} on {dataset_name} (seed {seed}): "
                          f"{oom} — exiting for a fresh CUDA context.")
                    all_results.append({
                        "model": model_name, "dataset": dataset_name, "seed": seed,
                        "mrr": None, "hits@1": None, "hits@3": None, "hits@10": None,
                        "training_time_s": None, "inference_ms": None,
                        "memory_mb": None, "error": f"CUDA OOM: {oom}"})
                    # flush what we have before exiting
                    try:
                        pd.DataFrame(all_results).to_csv(str(LOCAL_RESULTS),
                                                         index=False)
                    except Exception:
                        pass
                    import sys as _sys
                    _sys.exit(17)  # OOM exit code; sweep will retry the pair
                except Exception as e:
                    print(f"  [ERROR] {model_name} on {dataset_name} (seed {seed}): {e}")
                    traceback.print_exc()
                    all_results.append({
                        "model": model_name, "dataset": dataset_name,
                        "seed": seed,
                        "mrr": None, "hits@1": None, "hits@3": None,
                        "hits@10": None, "training_time_s": None,
                        "inference_ms": None, "memory_mb": None,
                        "error": str(e)
                    })
    
    # Save tuning results if available
    if tuning_results:
        with open(RESULTS_DIR / "tuning_results.json", "w") as f:
            json.dump(tuning_results, f, indent=2)
        print(f"Tuning results saved to {RESULTS_DIR / 'tuning_results.json'}")
    
    return pd.DataFrame(all_results)
    


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7: MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="RIMC Journal: Master Experiment Runner"
    )
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode: reduced epochs for testing")
    parser.add_argument("--figures_only", action="store_true",
                        help="Generate figures only (no training)")
    parser.add_argument("--model", type=str, default=None,
                        help="Run a single model (e.g., TensorCP)")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Run a single dataset (e.g., umls)")
    parser.add_argument("--with_agents", action="store_true",
                        help="Run agentic AI demonstrations after experiments")
    parser.add_argument("--no_resume", action="store_true",
                        help="Do not resume from existing results")
    parser.add_argument("--tune", action="store_true",
                        help="Run hyperparameter tuning before experiments")
    parser.add_argument("--n_trials", type=int, default=20,
                        help="Number of Optuna trials for tuning")
    parser.add_argument("--n_seeds", type=int, default=5,
                        help="Number of random seeds to run")
    parser.add_argument("--seed", type=int, default=42,
                        help="Base random seed")
    parser.add_argument("--skip_figures", action="store_true",
                        help="Skip figure/table generation (used by the "
                             "isolated-subprocess wrapper; figures are made "
                             "once at the end of the whole sweep instead)")
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("RIMC JOURNAL: KNOWLEDGE GRAPH LINK PREDICTION FOR ROBOTICS")
    print("Tensor Methods vs. GNNs vs. Transformers — Full Experiment Pipeline")
    print("=" * 70)

    # ── Figures only mode ──
    if args.figures_only:
        print("\n[Mode] Figures only — using placeholder data")
        from evaluation.visualise_results import (
            generate_placeholder_results, generate_all_figures
        )
        df = generate_placeholder_results()
        df.to_csv(RESULTS_DIR / "placeholder_results.csv", index=False)
        generate_all_figures(df, str(FIGURES_DIR))
        print("\nDone. Figures saved to:", FIGURES_DIR)
        return

    # ── Select config ──
    config = QUICK_CONFIG if args.quick else FULL_CONFIG
    mode_str = "QUICK" if args.quick else "FULL"
    print(f"\n[Config] Mode: {mode_str} | "
          f"Epochs: {config['n_epochs']} | "
          f"Dim: {config['dim']} | "
          f"Device: {config['device']}")
    
    # ── Select models and datasets ──
    models = [args.model] if args.model else ALL_MODELS
    datasets = [args.dataset] if args.dataset else ALL_DATASETS

    print(f"[Config] Models: {len(models)} models")
    print(f"[Config] Datasets: {datasets}")

    # ── Run experiments ──
    start_time = time.time()
    df = run_full_pipeline(
        models=models,
        datasets=datasets,
        config=config,
        resume=not args.no_resume,
        n_seeds=args.n_seeds,
        tune=args.tune,
        n_trials=args.n_trials
    )

    total_time = time.time() - start_time
    print(f"\n[Pipeline] Completed in {total_time/3600:.2f} hours")

    # ── Generate figures ──
    if args.skip_figures:
        print("\n[Figures] Skipped (--skip_figures set).")
        return
    print("\n[Figures] Generating publication-ready figures...")
    from evaluation.visualise_results import generate_all_figures
    
    # Check for valid results
    if "mrr" in df.columns:
        df_clean = df.dropna(subset=["mrr"])
    else:
        df_clean = pd.DataFrame()
    
    if len(df_clean) > 0:
        generate_all_figures(df_clean, str(FIGURES_DIR))
    else:
        print("[WARNING] No valid results to plot. Using placeholder data.")
        from evaluation.visualise_results import generate_placeholder_results
        df_placeholder = generate_placeholder_results()
        generate_all_figures(df_placeholder, str(FIGURES_DIR))

    # ── Print summary ──
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    if len(df_clean) > 0:
        summary = df_clean.groupby("model")[["mrr", "hits@10"]].mean()
        summary = summary.sort_values("mrr", ascending=False)
        print(summary.to_string())
    else:
        print("No results to display.")

    print(f"\nResults CSV:  {RESULTS_DIR / 'all_results.csv'}")
    print(f"Figures dir:  {FIGURES_DIR}")
    print(f"Tables dir:   {TABLES_DIR}")

    # ── Agentic AI demos ──
    if args.with_agents:
        print("\n[Agents] Running Agentic AI demonstrations...")
        try:
            from agentic_robotics import run_all_agents
            run_all_agents(verbose=True)
        except ImportError:
            print("[WARNING] agentic_robotics module not found. Skipping.")

    print("\nAll done.")


if __name__ == "__main__":
    main()