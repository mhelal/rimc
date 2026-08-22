"""
=============================================================================
RIMC Journal: Hyperparameter Tuning Module
=============================================================================
"""
import optuna
import torch
import numpy as np
from typing import Dict, Optional
from evaluation.trainer import Trainer, KGDataset, evaluate

def objective(trial, model_name: str, dataset, config: Dict, device):
    """
    Optuna objective function for hyperparameter tuning.
    """
    # Suggest hyperparameters
    dim = trial.suggest_categorical("dim", [50, 100, 150, 200])
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [128, 256, 512])
    dropout = trial.suggest_float("dropout", 0.1, 0.5)
    
    # Model-specific parameters
    if model_name == "TransE":
        margin = trial.suggest_float("margin", 0.5, 2.0)
    elif model_name == "RotatE":
        # No extra params
        pass
    elif model_name == "TensorTucker":
        dim_r = trial.suggest_categorical("dim_r", [25, 50, 75])
    
    # Build config
    trial_config = {
        **config,
        "dim": dim,
        "lr": lr,
        "batch_size": batch_size,
        "dropout": dropout,
        "n_epochs": 20,  # Reduced for tuning speed
        "patience": 5,
        "device": device,
    }
    
    # Model-specific additions
    if model_name == "TransE":
        trial_config["margin"] = margin
    elif model_name == "TensorTucker":
        trial_config["dim_r"] = dim_r
    
    # Create model
    from models.kg_models import get_model
    model = get_model(
        model_name,
        dataset.n_entities,
        dataset.n_relations,
        dim=dim,
        dropout=dropout
    )
    
    # Quick train and evaluate
    trainer = Trainer(model, dataset, trial_config)
    
    # Train for a few epochs
    for epoch in range(10):
        loss = trainer.train_epoch()
        
        # Evaluate every 2 epochs
        if epoch % 2 == 0:
            val_results = evaluate(
                model, dataset, split="valid",
                batch_size=256, device=device
            )
            val_mrr = val_results["mrr"]
            
            # Report to Optuna for pruning
            trial.report(val_mrr, epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()
    
    # Final validation
    val_results = evaluate(
        model, dataset, split="valid",
        batch_size=256, device=device
    )
    
    return val_results["mrr"]

def tune_model(model_name: str, dataset, config: Dict, n_trials: int = 20) -> Dict:
    """
    Run hyperparameter tuning for a model.
    
    Args:
        model_name: Name of the model
        dataset: KGDataset instance
        config: Base configuration
        n_trials: Number of Optuna trials
    
    Returns:
        Best hyperparameter configuration
    """
    device = config.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    study = optuna.create_study(
        direction="maximize",
        study_name=f"{model_name}_tuning",
        sampler=optuna.samplers.TPESampler(seed=42)
    )
    
    study.optimize(
        lambda trial: objective(trial, model_name, dataset, config, device),
        n_trials=n_trials,
        show_progress_bar=True
    )
    
    # Get best parameters
    best_params = study.best_params
    best_value = study.best_value
    
    print(f"\n✅ Best params for {model_name}: {best_params}")
    print(f"   Best MRR: {best_value:.4f}")
    
    # Merge with default config
    tuned_config = {**config, **best_params}
    
    return tuned_config, best_value