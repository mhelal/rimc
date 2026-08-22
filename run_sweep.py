#!/usr/bin/env python3
"""
run_sweep.py — subprocess-isolated, auto-resuming driver for the RIMC sweep.

WHY THIS EXISTS
---------------
A CUDA kernel fault (e.g. an out-of-bounds embedding lookup that raises
CUBLAS_STATUS_EXECUTION_FAILED) corrupts the CUDA context for the ENTIRE
process. Once that happens, every later experiment in the same process fails
at torch.manual_seed with a misleading "out of memory", and no amount of
gc.collect()/empty_cache() can recover it. The only guaranteed fix is process
isolation: run each (model, dataset) in its own subprocess, so a fatal fault
dies with the child and the parent keeps going.

WHAT IT DOES
------------
- Enumerates every (model, dataset) pair.
- Skips pairs already complete in the results CSV (auto-resume).
- Launches `python run_experiments.py --model M --dataset D --skip_figures`
  as an isolated subprocess, with a wall-clock timeout.
- Retries a pair up to --max-retries times if the subprocess crashes
  (non-zero exit, timeout, or segfault) but produced no rows.
- Records permanently-failed pairs in a JSON ledger so they're not retried
  forever across restarts.
- After the sweep, runs one final `--figures_only`-style figure/table pass.

USAGE
-----
    # (1) FULL: all models on all datasets (this is the default preset)
    python run_sweep.py
    python run_sweep.py --preset full        # identical, explicit

    # (2) STRESS: one representative model per family on the large-scale
    #     dataset(s), for the scaling / stress test
    python run_sweep.py --preset stress

    # overrides compose with either preset:
    python run_sweep.py --preset stress --datasets yago3_10 fb15k_237
    python run_sweep.py --models TensorCP RGCN --datasets umls
    python run_sweep.py --quick
    python run_sweep.py --per-experiment-timeout 3600
    python run_sweep.py --no-figures         # skip the final figure pass

This wrapper does NOT import torch. It only shells out, so it can never be
poisoned by a CUDA fault itself.
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

# ── Paths (kept consistent with run_experiments.py layout) ──────────────────
HERE = Path(__file__).resolve().parent
RUNNER = HERE / "run_experiments.py"
import os
# Keep results location in sync with run_experiments.py: both honor
# RIMC_RESULTS_DIR so you can move the CSV off a Drive/FUSE mount to local disk.
RESULTS_DIR = Path(os.environ.get("RIMC_RESULTS_DIR", str(HERE / "results")))
RESULTS_CSV = RESULTS_DIR / "all_results.csv"
# The ledger, like the results CSV and checkpoints, must be written to LOCAL disk:
# Google Drive's FUSE mount fails write_text with Errno 5 (Input/output error),
# which crashed run_sweep at the very end when saving the ledger. Authoritative
# ledger lives in RIMC_LOCAL_DIR (local); RESULTS_DIR gets a best-effort mirror.
LOCAL_DIR = Path(os.environ.get("RIMC_LOCAL_DIR", "/tmp/rimc_local"))
LOCAL_DIR.mkdir(parents=True, exist_ok=True)
LEDGER = LOCAL_DIR / "sweep_ledger.json"
LEDGER_MIRROR = RESULTS_DIR / "sweep_ledger.json"

# ── The full model/dataset grid. Keep in sync with run_experiments.py. ──────
# (Duplicated here intentionally so the wrapper needs no torch import.)
ALL_MODELS = [
    "TransE", "DistMult", "ComplEx", "RotatE", "TensorCP", "TensorTucker",
    "RGCN", "CompGCN", "LPBERT", "GraphTransformer", "HYPER2", "PolygonE",
    "ShrinkE", "HyperMono", "HAHE", "HyperFormer", "QUAD", "GRAN",
    "HyTransformer", "GETD", "S2S",
]
ALL_DATASETS = [
    "umls", "fb15k", "fb15k_237", "wn18rr", "yago3_10",
    "oro_orka", "driving_scene", "ros_node", "dscenekg", "knowledgecore_oro",
    # Hyper-relational (n-ary) datasets — need raw_nary/<name>/ statement files.
    "wd50k", "wd50k_33", "wd50k_66", "wd50k_100", "jf17k",
]

# ── Named presets ────────────────────────────────────────────────────────────
# A preset is just a (models, datasets) default pair, selected with --preset.
# Explicit --models / --datasets always override whatever the preset sets, so
# presets are a convenience, never a constraint. Edit these lists freely; this
# is the one place the representative sets are defined.
#
#   full   : everything (identical to passing no preset).
#   stress : ONE representative model per family, on the large-scale dataset(s),
#            for the scaling / stress test. The point is to characterise how each
#            architectural family behaves as entity count explodes (YAGO3-10 has
#            123k entities), without paying for all 21 models × 5 seeds on the
#            most expensive dataset. One member per family is enough to show the
#            scaling trend; the full matrix still runs on the cheaper benchmarks.
PRESETS = {
    "full": {
        "models": ALL_MODELS,
        "datasets": ALL_DATASETS,
    },
    "stress": {
        # one representative per family:
        #   TransE     — translational / distance-based
        #   ComplEx    — tensor factorisation (complex bilinear)
        #   TensorCP   — tensor factorisation (CP), the tensor-family headline
        #   RGCN       — graph neural network
        #   GraphTransformer — transformer / attention (binary)
        # (hyper-relational models are excluded: YAGO3-10 is a binary KG, so
        #  n-ary models have no qualifiers to consume here.)
        "models": ["TransE", "ComplEx", "TensorCP", "RGCN", "GraphTransformer"],
        # the scaling stressor(s): the largest-entity standard benchmark.
        "datasets": ["yago3_10"],
    },
}

# ── Model-family and dataset groups (building blocks for the presets below) ───
# Binary models: score a single (h, r, t) triple. Meaningful on ALL datasets,
# but on n-ary datasets they only see the main triple (qualifier-blind baseline).
BINARY_MODELS = [
    "TransE", "RotatE", "DistMult", "ComplEx", "TensorCP", "TensorTucker",
    "RGCN", "CompGCN", "LPBERT", "GraphTransformer",
]
# Hyper-relational (n-ary) models: consume qualifiers. Only meaningful on n-ary
# datasets — on a binary KG they have no qualifiers and reduce to weak baselines.
NARY_MODELS = [
    "HYPER2", "PolygonE", "ShrinkE", "HyperMono", "HAHE", "HyperFormer",
    "QUAD", "GRAN", "HyTransformer", "GETD", "S2S",
]
# The 4 cheap binary models used as the qualifier-blind ablation on n-ary data.
NARY_BASELINE_MODELS = ["TransE", "DistMult", "ComplEx", "TensorCP"]

STANDARD_BINARY_DS = ["umls", "fb15k_237", "wn18rr"]   # (YAGO handled separately)
NARY_CORE_DS       = ["wd50k", "jf17k"]                # the 2 primary n-ary sets
NARY_DENSITY_DS    = ["wd50k_33", "wd50k_66", "wd50k_100"]  # qualifier-density sweep
ROBOTICS_DS        = ["oro_orka", "driving_scene", "ros_node",
                      "dscenekg", "knowledgecore_oro"]

# ── Paper-1 (benchmark) reduced-scope presets ────────────────────────────────
# The full 21×15×5 grid is ~80-90 GPU-days and mostly meaningless cells (n-ary
# models on binary data and vice-versa). These presets run only the MEANINGFUL
# cells, in the order that gets a submittable Paper 1 fastest. See
# COMPUTE_PLANNING.md for the full rationale and cost model.
PRESETS.update({
    # 1. Standard binary benchmark backbone: classical/tensor/GNN/transformer
    #    on the three clean binary datasets. ~11 GPU-days. Run this FIRST.
    "p1_binary": {
        "models": BINARY_MODELS,
        "datasets": STANDARD_BINARY_DS,
    },
    # 2. The n-ary novelty core: hyper-relational models on the 2 primary n-ary
    #    datasets (not all 5 — halves the cost, still supports the main claim).
    #    Requires raw_nary/{wd50k,jf17k}/ statement files.
    "p1_nary": {
        "models": NARY_MODELS,
        "datasets": NARY_CORE_DS,
    },
    # 3. Qualifier-blind ablation: cheap binary models on the n-ary datasets,
    #    to show what is lost by ignoring qualifiers (Ablation B).
    "p1_nary_ablation": {
        "models": NARY_BASELINE_MODELS,
        "datasets": NARY_CORE_DS,
    },
    # 4. Qualifier-density sweep (second pass, run while writing): the same
    #    n-ary models across WD50K 33/66/100 to trace performance vs density.
    "p1_density": {
        "models": NARY_MODELS,
        "datasets": NARY_DENSITY_DS,
    },
    # 5. Robotics tier: everything relevant on the (small, cheap) robotics KGs.
    #    Feeds all three papers. BLOCKED until the robotics datasets are rebuilt
    #    (currently degenerate / un-downloadable — see COMPUTE_PLANNING.md).
    "robotics": {
        "models": BINARY_MODELS + NARY_MODELS,
        "datasets": ROBOTICS_DS,
    },
})


def load_completed(n_seeds: int):
    """Return a set of (model, dataset) pairs that already have all seeds done.

    A pair counts as complete when the CSV holds at least `n_seeds` rows for it
    that are not error rows (mrr not null). Partially-complete pairs are re-run;
    run_experiments.py's own per-seed resume then skips the seeds already there.
    """
    if not RESULTS_CSV.exists():
        return set(), {}
    try:
        df = pd.read_csv(RESULTS_CSV)
    except Exception:
        return set(), {}
    if "model" not in df.columns or "dataset" not in df.columns:
        return set(), {}

    have_mrr = df["mrr"].notna() if "mrr" in df.columns else pd.Series(
        [False] * len(df))
    good = df[have_mrr]
    counts = good.groupby(["model", "dataset"]).size().to_dict()
    complete = {pair for pair, c in counts.items() if c >= n_seeds}
    return complete, counts


def load_ledger():
    # Prefer the local authoritative ledger; fall back to the Drive mirror if the
    # local one is missing (e.g. first run after moving to local disk).
    for src in (LEDGER, LEDGER_MIRROR):
        try:
            if src.exists():
                return json.loads(src.read_text())
        except Exception:
            continue
    return {}


def save_ledger(ledger: dict):
    # Authoritative write to LOCAL disk (never crashes the sweep). Then a
    # best-effort mirror to RESULTS_DIR (possibly Drive) — if that fails (Errno 5
    # on a FUSE mount) it is a non-fatal warning, because the local ledger is the
    # source of truth.
    text = json.dumps(ledger, indent=2)
    try:
        LOCAL_DIR.mkdir(parents=True, exist_ok=True)
        LEDGER.write_text(text)
    except Exception as e:
        print(f"[ledger] local write failed (non-fatal): {type(e).__name__}: {e}")
    try:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        LEDGER_MIRROR.write_text(text)
    except Exception as e:
        print(f"[ledger] Drive mirror skipped (non-fatal): "
              f"{type(e).__name__}: {e}")


def run_one(model: str, dataset: str, extra_args, timeout: int) -> tuple:
    """Run a single (model, dataset) in an isolated subprocess.

    Returns (status, elapsed_seconds) where status is one of
    'ok', 'crash', 'timeout'.
    """
    cmd = [
        sys.executable, str(RUNNER),
        "--model", model,
        "--dataset", dataset,
        "--skip_figures",
    ] + list(extra_args)

    start = time.time()
    try:
        proc = subprocess.run(
            cmd,
            timeout=timeout,
            # Let child inherit stdout/stderr so you see live training logs.
        )
        elapsed = time.time() - start
        if proc.returncode == 0:
            return "ok", elapsed
        # Negative return code on POSIX == killed by signal (e.g. segfault).
        return "crash", elapsed
    except subprocess.TimeoutExpired:
        return "timeout", time.time() - start


def main():
    ap = argparse.ArgumentParser(description="Isolated auto-resuming sweep")
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), default="full",
                    help="Named model/dataset set. 'full' = all 21 models on all "
                         "datasets (default); 'stress' = one representative model "
                         "per family on the large-scale dataset(s) for the scaling "
                         "test. --models/--datasets override the preset.")
    ap.add_argument("--models", nargs="*", default=None,
                    help="Subset of models (overrides the preset)")
    ap.add_argument("--datasets", nargs="*", default=None,
                    help="Subset of datasets (overrides the preset)")
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--quick", action="store_true",
                    help="Pass --quick through to the runner")
    ap.add_argument("--per-experiment-timeout", type=int, default=18000,
                    help="Wall-clock seconds before a subprocess is killed "
                         "(default 7200 = 2h)")
    ap.add_argument("--max-retries", type=int, default=2,
                    help="Retries for a pair that crashes without output")
    ap.add_argument("--no-figures", action="store_true",
                    help="Skip the final figure/table generation pass")
    ap.add_argument("--no-resume", action="store_true",
                    help="Ignore existing results and ledger; run everything")
    args = ap.parse_args()

    # Preset sets the defaults; explicit --models/--datasets override it.
    preset = PRESETS[args.preset]
    models = args.models or preset["models"]
    datasets = args.datasets or preset["datasets"]

    # Pass-through args for the runner (mode + seed count).
    extra = ["--n_seeds", str(args.n_seeds)]
    if args.quick:
        extra.append("--quick")

    ledger = {} if args.no_resume else load_ledger()

    print("=" * 70)
    print("RIMC ISOLATED SWEEP")
    print(f"  preset   : {args.preset}")
    print(f"  models   : {len(models)}   datasets: {len(datasets)}")
    print(f"  seeds    : {args.n_seeds}   timeout/exp: "
          f"{args.per_experiment_timeout}s   retries: {args.max_retries}")
    print(f"  results  : {RESULTS_CSV}")
    print("=" * 70)

    pairs = [(m, d) for m in models for d in datasets]
    total = len(pairs)
    t0 = time.time()

    for i, (model, dataset) in enumerate(pairs, 1):
        key = f"{model}|{dataset}"

        # Skip pairs already complete in the CSV.
        if not args.no_resume:
            complete, _ = load_completed(args.n_seeds)
            if (model, dataset) in complete:
                print(f"[{i}/{total}] {model} on {dataset}: complete, skip")
                continue
            # Skip pairs permanently marked failed (exhausted retries earlier).
            if ledger.get(key, {}).get("status") == "failed":
                print(f"[{i}/{total}] {model} on {dataset}: "
                      f"previously failed, skip (delete ledger to retry)")
                continue

        # Try (with retries) until we get 'ok', or exhaust attempts.
        attempts = 0
        status = None
        while attempts <= args.max_retries:
            attempts += 1
            print(f"\n[{i}/{total}] {model} on {dataset} "
                  f"(attempt {attempts}/{args.max_retries + 1})")
            status, elapsed = run_one(
                model, dataset, extra, args.per_experiment_timeout)
            print(f"    -> {status} in {elapsed/60:.1f} min")

            # Did this pair produce any successful rows despite a non-zero exit?
            _, counts = load_completed(args.n_seeds)
            produced = counts.get((model, dataset), 0)

            if status == "ok":
                break
            if produced > 0:
                # Partial progress was saved; a retry will resume remaining
                # seeds via the runner's own per-seed skip. Keep going only if
                # not yet at n_seeds.
                if produced >= args.n_seeds:
                    status = "ok"
                    break
            # crash/timeout with no new progress: retry loop continues.

        # Record outcome in the ledger.
        _, counts = load_completed(args.n_seeds)
        produced = counts.get((model, dataset), 0)
        ledger[key] = {
            "status": "ok" if produced >= args.n_seeds else "failed",
            "seeds_done": int(produced),
            "last_status": status,
            "updated": datetime.now().isoformat(timespec="seconds"),
        }
        save_ledger(ledger)

        if produced < args.n_seeds:
            print(f"    [!] {model} on {dataset} incomplete "
                  f"({produced}/{args.n_seeds}); marked failed in ledger.")

    dur = (time.time() - t0) / 3600
    print("\n" + "=" * 70)
    print(f"Sweep finished in {dur:.2f} h")
    ok = sum(1 for v in ledger.values() if v.get("status") == "ok")
    bad = sum(1 for v in ledger.values() if v.get("status") == "failed")
    print(f"  complete pairs: {ok}   failed pairs: {bad}")
    print(f"  ledger: {LEDGER}")
    print("=" * 70)

    # Final figure/table pass, once, in its own subprocess.
    if not args.no_figures and RESULTS_CSV.exists():
        print("\n[Figures] Generating final figures/tables from all results...")
        subprocess.run(
            [sys.executable, str(RUNNER), "--figures_only"],
            timeout=1800,
        )


if __name__ == "__main__":
    main()
