# RIMC — Faithful Benchmark of Knowledge-Graph Link Prediction for Robotics KGs

Reproducibility package for *"A Faithful Empirical Benchmark of Knowledge-Graph
Link-Prediction Models for Robotics and Manufacturing Knowledge Graphs"*
(Robotics: Integration, Manufacturing and Control — RIMC).

Twenty-one link-prediction models across five families, each reimplemented to
match its source publication and validated against published values, evaluated on
three standard benchmarks and three real robotics knowledge graphs.

## Headline findings

- **The model ranking inverts on small, sparse robotics graphs.** Trilinear tensor
  models (ComplEx, DistMult, TensorCP) lead on standard benchmarks but collapse to
  near-chance (MRR 0.010–0.018) on ORO/ORKA and ROS-node, where translational and
  rotational models reach 0.406–0.460. On a denser robotics graph the ranking
  partially reconverges — consistent with a per-relation data-density mechanism.
- **Accuracy and explanation faithfulness are distinct axes.** Under an
  ablation-based faithfulness test, the most accurate model on a graph is
  frequently not the most faithfully explainable one.

## Install

```bash
conda create -n rimc python=3.12 -y && conda activate rimc
# install torch matching your CUDA first if the default wheel does not:
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

**Set persistent paths before running** (see *Gotchas* — `/tmp` clearing has
destroyed checkpoints on this project before):

```bash
export RIMC_CKPT_DIR=~/rimc_checkpoints
export RIMC_LOCAL_DIR=~/rimc_local
```

## Data

Raw robotics ontologies are **not committed** (one file is ~130 MB, over GitHub's
limit). Fetch and convert them:

```bash
python datasets/robotics_data_prep.py oro_orka
python datasets/robotics_data_prep.py knowledgecore_oro
python datasets/robotics_data_prep.py dscenekg
python subsample_driving_scene.py --target-entities 8000   # driving_scene_sub
```

Loaders raise an explicit error rather than substituting synthetic data if a
source file is absent — no result in this repository is produced from synthetic
data.

## Run

```bash
# full sweep (subprocess per cell, resumable)
python run_sweep.py --preset full --datasets umls fb15k_237 wn18rr \
  --models TransE DistMult ComplEx RotatE TensorCP TensorTucker RGCN CompGCN

# single cell
python run_experiments.py --model TransE --dataset oro_orka --n_seeds 5

# explainability comparison (needs seed-0 checkpoints)
python xai_robotics_compare.py --dataset oro_orka \
  --models TensorCP TensorTucker DistMult ComplEx TransE RotatE --n-triples 100

# paper figures (PDF + SVG)
python generate_paper_figures.py --results all_results.csv --outdir figures
```

## Repository layout

| Path | Role |
|---|---|
| `models/kg_models.py` | All model implementations + `MODEL_REGISTRY` |
| `models/*.py` | Standalone module variants of the hyper-relational models |
| `evaluation/trainer.py` | Training loop, adaptive chunked evaluation, checkpointing |
| `evaluation/xai_explainer.py` | Per-model explainers + `QualitativeEvaluator` |
| `evaluation/visualise_results.py` | Figure/table pipeline |
| `datasets/kg_datasets.py` | Dataset loaders and `load_dataset()` dispatcher |
| `run_experiments.py` | Single-run pipeline |
| `run_sweep.py` | Multi-cell orchestrator with resume + ledger |
| `xai_robotics_compare.py` | Ablation-faithfulness comparison with MRR conditioning |
| `generate_paper_figures.py` | Paper figures from `all_results.csv` |

## Gotchas (hard-won — read before extending)

1. **Never write results, checkpoints, or the ledger to a Google Drive / FUSE
   mount.** It fails `os.replace` and `torch.save` intermittently. Everything
   authoritative writes to local disk; Drive is a best-effort mirror only.
2. **`RIMC_CKPT_DIR` / `RIMC_LOCAL_DIR` must be persistent paths, not `/tmp`.**
3. **`--no_resume` overwrites the entire shared results CSV**, not just the cell
   being retrained. Snapshot between calls (see `retrain_xai_checkpoints.sh`
   pattern) and merge once with `merge_missing_seeds.py`.
4. **The results CSV may contain two names for the same model** (`Tensor-CP` vs
   `TensorCP`, `R-GCN` vs `RGCN`), accumulated across sessions. Canonicalise, then
   de-duplicate on `(model, dataset, seed)`, before any aggregation —
   `generate_paper_figures.py` does this automatically.
5. **Several models are defined twice** — once in `models/<name>.py` and again
   inline in `models/kg_models.py`, which imports the module version and then
   shadows it with the inline class. **The inline definition in `kg_models.py` is
   the one that runs.** See *Known issues*.

## Known issues / limitations

- **Duplicate model definitions.** HAHE, GETD, GRAN, QUAD, S2S, ShrinkE, PolygonE,
  HyperMono, HyperFormer, HyTransformer and HYPER2 each exist in both a standalone
  module and inline in `kg_models.py`. The inline version wins at import. This
  should be consolidated to one authoritative definition per model.
- **Architectural scaling limits (reported in the paper, not worked around).**
  GraphTransformer and HAHE materialise dataset-sized dense structures and are
  infeasible on large binary KGs; guards now fail fast rather than hang.
  Hyperbolic/box models (HYPER2, PolygonE, ShrinkE) under-perform under a
  Euclidean optimiser; Riemannian optimisation is the known remedy.
- **n-ary models are evaluated on binary-projected facts**, i.e. outside their
  design regime. WD50K/JF17K evaluation is future work.
- **LPBERT** is excluded from shared sweeps: it poisons the CUDA context on this
  setup and must be run in isolation.

## Citation

See `CITATION.cff`. Please also cite the original publication of each model you
use — `rimc_references.bib` contains all of them.

## License

MIT — see `LICENSE`.
