#!/usr/bin/env python3
"""
SURVIVABLE EXPERIMENT PIPELINE — generalised template
=====================================================
Distilled from the RIMC sweep harness (run_experiments.py / run_sweep.py /
evaluation/trainer.py). Every mechanism here exists because its absence cost
real results at least once:

  * local-disk authoritative writes ........ (Drive/FUSE corrupted checkpoints)
  * merge-resume from existing CSV ......... (restart without redoing cells)
  * per-op guarded GPU cleanup ............. (one try/except around all ops let
                                              a failed synchronize() skip
                                              empty_cache() -> OOM cascade)
  * cleanup in `finally` ................... (an OOM must not leak into the
                                              next cell)
  * degeneracy guard ....................... (empty/one-entity datasets produce
                                              spurious perfect scores)
  * crash-proof, non-fatal checkpoints ..... (a checkpoint failure must never
                                              kill a finished run)
  * subprocess isolation mode .............. (a model that poisons the CUDA
                                              context — the LPBERT lesson —
                                              cannot cascade into later cells)

HOW TO USE
----------
1. Fill in DATASETS (section A) — name -> loader returning a DatasetBundle.
2. Fill in MODELS   (section B) — name -> factory(bundle, seed, device).
3. Fill in train_and_evaluate (section C) — your training loop + metrics dict.
4. Run:  python pipeline.py --models m1,m2 --datasets d1,d2 --seeds 5
   Resume is automatic; add --isolate for the poisonous-model mode.
Everything else (resume, cleanup, guards, CSV schema, emergency saves) is
already wired and should not need editing.
"""
from __future__ import annotations
import argparse, csv, dataclasses, gc, json, os, random, subprocess, sys, time, traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
try:
    import torch
except ImportError:
    torch = None

# ──────────────────────────────────────────────────────────────────────────────
# Paths: LOCAL disk is authoritative. Never write results/checkpoints straight
# to a synced/FUSE mount; mirror afterwards if you need cloud copies.
# ──────────────────────────────────────────────────────────────────────────────
ROOT        = Path(os.environ.get("EXP_ROOT", Path(__file__).resolve().parent))
RESULTS_DIR = Path(os.environ.get("EXP_RESULTS_DIR", ROOT / "results"))
CKPT_DIR    = Path(os.environ.get("EXP_CKPT_DIR",    ROOT / "checkpoints"))
MIRROR_DIR  = os.environ.get("EXP_MIRROR_DIR")            # optional, e.g. Drive
RESULTS_CSV       = RESULTS_DIR / "all_results.csv"
EMERGENCY_CSV     = RESULTS_DIR / "all_results_emergency.csv"
for d in (RESULTS_DIR, CKPT_DIR): d.mkdir(parents=True, exist_ok=True)

CSV_FIELDS = ["model","dataset","seed","status",          # identity + outcome
              # ── metrics: rename/extend for your task, keep model/dataset/seed
              "metric_primary","metric_2","metric_3",
              "train_time_s","inference_ms","peak_mem_mb","n_parameters",
              "error"]

# ══════════════════════════════════════════════════════════════════════════════
# A. DATASETS — FILL IN ═══════════════════════════════════════════════════════
# A loader returns a DatasetBundle. Keep loaders REAL-DATA-ONLY: raise rather
# than synthesise, so a broken path can never silently produce fake results.
# ══════════════════════════════════════════════════════════════════════════════
@dataclasses.dataclass
class DatasetBundle:
    name: str
    train: Any                      # your training split object
    valid: Any
    test:  Any
    meta:  Dict[str, Any]           # e.g. n_entities, n_relations, n_classes…

def load_my_dataset_1() -> DatasetBundle:
    # ── FILL IN: parse your real files; raise FileNotFoundError if absent.
    raise NotImplementedError("Fill in load_my_dataset_1()")

DATASETS: Dict[str, Callable[[], DatasetBundle]] = {
    # "my_dataset_1": load_my_dataset_1,
    # ── FILL IN: one entry per dataset
}

def validate_dataset(b: DatasetBundle) -> List[str]:
    """Degeneracy guard. Return a list of reasons the dataset is UNUSABLE;
    empty list = valid. A degenerate dataset must be skipped, not scored:
    a single-entity graph gives every model a perfect MRR and poisons tables."""
    reasons = []
    # ── FILL IN for your data type; examples for a KG:
    # if b.meta["n_entities"] < 2: reasons.append("fewer than 2 entities")
    # if len(b.test) == 0:         reasons.append("empty test split")
    # if b.meta["n_relations"] < 2 and all_facts_identical(b): reasons.append(...)
    return reasons

# ══════════════════════════════════════════════════════════════════════════════
# B. MODELS — FILL IN ═════════════════════════════════════════════════════════
# A factory builds a fresh model for (bundle, seed). Keep ONE authoritative
# implementation per model; archive variants under legacy/, never as *_old.py
# in the working tree — the filename must indicate the source of record.
# ══════════════════════════════════════════════════════════════════════════════
MODELS: Dict[str, Callable[[DatasetBundle, int, str], Any]] = {
    # "my_model": lambda b, seed, device: MyModel(b.meta, dim=200).to(device),
    # ── FILL IN: one entry per model
}
ISOLATE_ALWAYS = set(
    # Models known to poison the process/CUDA context go here; they are run in
    # a fresh subprocess even without --isolate (the LPBERT lesson).
    # "my_fragile_transformer",
)

# ══════════════════════════════════════════════════════════════════════════════
# C. TRAIN + EVALUATE — FILL IN ═══════════════════════════════════════════════
# Contract: return a metrics dict with at least "metric_primary". Support
# resume via ckpt_path: save periodically, load-and-continue if it exists.
# Raise on failure; the harness handles classification and cleanup.
# ══════════════════════════════════════════════════════════════════════════════
def train_and_evaluate(model: Any, bundle: DatasetBundle, seed: int,
                       device: str, ckpt_path: Path) -> Dict[str, float]:
    # ── FILL IN. Skeleton:
    # if ckpt_path.exists(): load state + epoch  (mid-training resume)
    # for epoch ...: train; every K epochs torch.save({... on CPU}, tmp) then
    #     os.replace(tmp, ckpt_path)             (atomic, crash-proof)
    # metrics = evaluate(model, bundle.test)
    # return {"metric_primary": mrr, "metric_2": hits1, "metric_3": hits10}
    raise NotImplementedError("Fill in train_and_evaluate()")

# ──────────────────────────────────────────────────────────────────────────────
# GPU hygiene. Each op guarded SEPARATELY: if synchronize() throws (a poisoned
# context does exactly that), empty_cache()/gc must still run, or every
# subsequent cell inherits the leak and OOMs.
# ──────────────────────────────────────────────────────────────────────────────
def gpu_cleanup(tag: str = "") -> None:
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        for op in (torch.cuda.synchronize, torch.cuda.empty_cache,
                   torch.cuda.reset_peak_memory_stats):
            try: op()
            except Exception as e:
                print(f"  [gpu-cleanup{(' '+tag) if tag else ''}] {op.__name__} failed (continuing): {e}")
        gc.collect()

def gpu_report() -> str:
    if torch is None or not torch.cuda.is_available(): return "cpu"
    p = torch.cuda.get_device_properties(0)
    a = torch.cuda.memory_allocated(0)/2**20
    r = torch.cuda.memory_reserved(0)/2**20
    return f"{a:.0f}MB alloc / {r:.0f}MB reserved / {p.total_memory/2**20:.0f}MB total"

def set_all_seeds(seed: int) -> None:
    random.seed(seed); np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

# ──────────────────────────────────────────────────────────────────────────────
# Results ledger: append-only CSV, atomic-ish, with merge-resume.
# ──────────────────────────────────────────────────────────────────────────────
def load_done() -> set:
    done = set()
    if RESULTS_CSV.exists():
        for row in csv.DictReader(open(RESULTS_CSV)):
            if row.get("status") == "ok":
                done.add((row["model"], row["dataset"], int(row["seed"])))
    return done

def append_row(row: Dict[str, Any]) -> None:
    row = {k: row.get(k, "") for k in CSV_FIELDS}
    for target in (RESULTS_CSV, EMERGENCY_CSV):
        try:
            new = not target.exists()
            with open(target, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                if new: w.writeheader()
                w.writerow(row)
        except Exception as e:                       # results must never be lost
            print(f"  [ledger] write to {target.name} failed: {e}")
    if MIRROR_DIR:
        try:
            import shutil; shutil.copy2(RESULTS_CSV, Path(MIRROR_DIR)/RESULTS_CSV.name)
        except Exception:
            pass                                     # the mirror is best-effort

def classify_error(e: BaseException) -> str:
    s = str(e).lower()
    if "out of memory" in s or "cuda" in s and "alloc" in s: return "oom"
    if "cuda" in s or "cublas" in s or "cudnn" in s:         return "cuda-poison"
    return "error"

# ──────────────────────────────────────────────────────────────────────────────
# One cell = (model, dataset, seed). All survivability lives here.
# ──────────────────────────────────────────────────────────────────────────────
def run_cell(model_name: str, dataset_name: str, seed: int, device: str) -> Dict[str, Any]:
    print(f"\n=== {model_name} / {dataset_name} / seed {seed}   [{gpu_report()}]")
    gpu_cleanup("pre")                                    # start from a clean context
    row: Dict[str, Any] = dict(model=model_name, dataset=dataset_name, seed=seed)
    t0 = time.time()
    try:
        bundle = DATASETS[dataset_name]()
        reasons = validate_dataset(bundle)
        if reasons:
            row.update(status="skipped-degenerate", error="; ".join(reasons))
            print(f"  [SKIP] degenerate dataset: {reasons}"); return row
        set_all_seeds(seed)
        model = MODELS[model_name](bundle, seed, device)
        if torch is not None and hasattr(model, "parameters"):
            row["n_parameters"] = sum(p.numel() for p in model.parameters())
        ckpt = CKPT_DIR / f"{model_name}_{dataset_name}_s{seed}.pt"
        metrics = train_and_evaluate(model, bundle, seed, device, ckpt)
        row.update(metrics); row["status"] = "ok"
        row["train_time_s"] = round(time.time()-t0, 2)
        if torch is not None and torch.cuda.is_available():
            row["peak_mem_mb"] = round(torch.cuda.max_memory_allocated(0)/2**20, 1)
        # final checkpoint: CPU state_dict, and NON-FATAL on failure —
        # a checkpoint error must never destroy a completed result.
        try:
            if torch is not None and hasattr(model, "state_dict"):
                cpu_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save(cpu_sd, CKPT_DIR / f"{model_name}_{dataset_name}_s{seed}_final.pt")
        except Exception as e:
            print(f"  [checkpoint] final save skipped (non-fatal): {e}")
        print(f"  [ok] {metrics}  in {row['train_time_s']}s")
        return row
    except BaseException as e:
        kind = classify_error(e)
        row.update(status=kind, error=str(e)[:400])
        print(f"  [{kind.upper()}] {e}"); traceback.print_exc(limit=2)
        if kind == "cuda-poison":
            # The context may be unrecoverable in-process. Record it; the
            # driver decides whether to abort or continue in isolation mode.
            row["_poison"] = True
        return row
    finally:
        # Cleanup runs on success AND failure — an OOM here must not leak
        # allocations into the next cell.
        gpu_cleanup("post")

# ──────────────────────────────────────────────────────────────────────────────
# Isolation mode: run one cell in a fresh subprocess. A poisoned CUDA context
# dies with the child instead of cascading through the sweep.
# ──────────────────────────────────────────────────────────────────────────────
def run_cell_isolated(model_name, dataset_name, seed) -> None:
    cmd = [sys.executable, __file__, "--_cell",
           model_name, dataset_name, str(seed)]
    r = subprocess.run(cmd, timeout=int(os.environ.get("EXP_CELL_TIMEOUT", 86400)))
    if r.returncode != 0:
        append_row(dict(model=model_name, dataset=dataset_name, seed=seed,
                        status="isolated-crash", error=f"exit {r.returncode}"))

# ──────────────────────────────────────────────────────────────────────────────
# Driver: grid × seeds, merge-resume, per-cell dispatch.
# ──────────────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models",   default="all")
    ap.add_argument("--datasets", default="all")
    ap.add_argument("--seeds",    type=int, default=5)
    ap.add_argument("--isolate",  action="store_true",
                    help="run every cell in a fresh subprocess")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--_cell", nargs=3, metavar=("M","D","S"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"

    if args._cell:                                        # child process entry
        m, d, s = args._cell
        append_row(run_cell(m, d, int(s), device)); return

    models   = list(MODELS)   if args.models=="all"   else args.models.split(",")
    datasets = list(DATASETS) if args.datasets=="all" else args.datasets.split(",")
    done = set() if args.no_resume else load_done()
    if done: print(f"[resume] {len(done)} completed cells found; they will be skipped")

    grid = [(m,d,s) for d in datasets for m in models for s in range(args.seeds)]
    todo = [(m,d,s) for (m,d,s) in grid if (m,d,s) not in done]
    print(f"[plan] {len(todo)}/{len(grid)} cells to run on {device}")

    for i,(m,d,s) in enumerate(todo, 1):
        print(f"\n───────────── cell {i}/{len(todo)}")
        if args.isolate or m in ISOLATE_ALWAYS:
            run_cell_isolated(m, d, s)
        else:
            row = run_cell(m, d, s, device)
            append_row(row)
            if row.get("_poison"):
                print("[driver] CUDA context poisoned — remaining cells will run "
                      "in isolation mode for safety")
                args.isolate = True
    print(f"\n[done] ledger: {RESULTS_CSV}")

if __name__ == "__main__":
    main()
