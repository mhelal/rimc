"""
XAI comparison across model families on the robotics KGs (fixed for the real
project structure).

Runs the model-specific explainers from xai_explainer.py on trained robotics
checkpoints, adds a rigorous ABLATION-faithfulness test, and writes a paper-ready
table + figure per dataset.

Run (rimc env, project root):
    export RIMC_CKPT_DIR=/tmp/rimc_checkpoints   # or your real checkpoint dir
    for DS in oro_orka ros_node driving_scene_sub; do
      python xai_robotics_compare.py --dataset $DS \
        --models TensorCP TensorTucker DistMult ComplEx TransE RotatE \
        --n-triples 100
    done
"""
import argparse, json, os
from pathlib import Path
import numpy as np
import torch

# --- project imports (match run_experiments.py's structure) ---
from models.kg_models import MODEL_REGISTRY
from datasets.kg_datasets import (
    load_oro_orka, load_dscenekg, load_knowledgecore_oro, _load_from_disk,
)
# xai_explainer.py may live at the project root OR under evaluation/ (its header
# says evaluation/xai_explainer.py). Import from wherever it actually is.
try:
    from evaluation import xai_explainer as X
except ModuleNotFoundError:
    try:
        import xai_explainer as X
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "Could not import xai_explainer from evaluation/ or project root. "
            "Place xai_explainer.py in the evaluation/ package (alongside "
            "trainer.py), or run from the directory that contains it. "
            f"Original: {e}")

# dataset key -> loader. driving_scene_sub / ros_node load from disk by name.
LOADERS = {
    "oro_orka": load_oro_orka,
    "dscenekg": load_dscenekg,
    "driving_scene": load_dscenekg,
    "knowledgecore_oro": load_knowledgecore_oro,
    "ros_node": load_knowledgecore_oro,
}

EXPLAINER_MAP = {
    "TensorCP": "TensorCPExplainer",
    "TensorTucker": "TensorTuckerExplainer",
    "TransE": "TransEExplainer",
    "DistMult": "DistMultExplainer",
    "ComplEx": "ComplExExplainer",
    "RotatE": "RotatEExplainer",
}


def load_ds(name):
    """Return a small namespace with the fields the driver needs, from the
    project's dict-returning loaders (keys: name, train/valid/test, entity2id,
    relation2id, n_entities, n_relations)."""
    if name in LOADERS:
        try:
            d = LOADERS[name]()
        except Exception:
            d = _load_from_disk(name)
    else:
        d = _load_from_disk(name)
    class DS: pass
    ds = DS()
    ds.name = d.get("name", name)
    ds.n_entities = d["n_entities"]
    ds.n_relations = d["n_relations"]
    ds.entity2id = d["entity2id"]
    ds.relation2id = d["relation2id"]
    # test triples as integer id tuples
    e2i, r2i = d["entity2id"], d["relation2id"]
    def to_ids(trip):
        out = []
        for h, r, t in trip:
            hi = h if isinstance(h, int) else e2i.get(h)
            ri = r if isinstance(r, int) else r2i.get(r)
            ti = t if isinstance(t, int) else e2i.get(t)
            if None not in (hi, ri, ti):
                out.append((int(hi), int(ri), int(ti)))
        return out
    ds.test = to_ids(d["test"])
    ds.ckpt_key = name   # the --dataset arg = how checkpoints were named
    return ds


def ablation_faithfulness(model, explanation, h_idx, r_idx, t_idx):
    """Zero the dims the explanation flagged important; measure fractional score
    drop. High => genuinely faithful. Works for factor/dim explanations."""
    dims = []
    if "top_factors" in explanation:
        dims = [f["factor"] for f in explanation["top_factors"] if "factor" in f]
    elif "top_dim_contributions" in explanation:
        dims = [d.get("dim", d.get("dimension")) for d in explanation["top_dim_contributions"]]
        dims = [d for d in dims if d is not None]
    if not dims:
        return None
    # Mask the flagged dims across ALL entity-embedding tables the model has:
    # ent_emb (TransE/DistMult/RotatE), ent_head+ent_tail (CP/TuckER),
    # ent_re+ent_im (ComplEx). Restore every table afterwards.
    ent_attrs = [a for a in ("ent_emb", "ent_head", "ent_tail",
                             "ent_re", "ent_im") if hasattr(model, a)]
    if not ent_attrs:
        return None
    embs = [getattr(model, a) for a in ent_attrs]
    with torch.no_grad():
        s_full = float(model.score(h_idx, r_idx, t_idx).item())
        saved = [e.weight.data.clone() for e in embs]
        try:
            for e in embs:
                safe = [d for d in dims if d < e.weight.shape[1]]
                e.weight.data[:, safe] = 0.0
            s_abl = float(model.score(h_idx, r_idx, t_idx).item())
        finally:
            for e, sv in zip(embs, saved):
                e.weight.data.copy_(sv)
    return max(0.0, min(1.0, (s_full - s_abl) / (abs(s_full) + 1e-9)))


def pick_triples(model, ds, n, device):
    picks = []
    with torch.no_grad():
        for (h, r, t) in ds.test:
            s = float(model.score(torch.tensor([h], device=device),
                                  torch.tensor([r], device=device),
                                  torch.tensor([t], device=device)).item())
            picks.append((s, h, r, t))
    picks.sort(reverse=True)
    return [(h, r, t) for _, h, r, t in picks[:n]]


def run_model(mname, ds, ckpt_dir, n, device):
    model = MODEL_REGISTRY[mname](n_entities=ds.n_entities,
                                  n_relations=ds.n_relations, dim=100)
    # The checkpoint files are named by the DATASET KEY used at training time,
    # which may differ from ds.name (e.g. loader maps ros_node -> knowledgecore
    # internally, but checkpoints are "<model>_ros_node_seed0.pt"). Use the key.
    ckpt_key = getattr(ds, "ckpt_key", ds.name)
    ckpt = Path(ckpt_dir) / f"{mname}_{ckpt_key}_seed0.pt"
    if not ckpt.exists():
        # some pipelines name the final ckpt differently; try a couple
        alt = list(Path(ckpt_dir).glob(f"{mname}_{ds.name}*.pt"))
        if alt:
            ckpt = alt[0]
    state = torch.load(ckpt, map_location=device)
    sd = state.get("model_state", state)
    try:
        model.load_state_dict(sd)
    except RuntimeError as e:
        # A checkpoint that EXISTS but doesn't match the current dataset size is
        # a STALE checkpoint (e.g. from an earlier/smaller version of this
        # dataset), not a "no checkpoint" case. Report it distinctly and clearly
        # -- this is the failure mode that cost real debugging time: the file
        # was found, so the generic "no checkpoint" message never fired, but the
        # weights inside are for a different (usually smaller) entity/relation
        # count than the current dataset.
        first_key = next((k for k in sd if k.endswith(".weight")), None)
        found_shape = tuple(sd[first_key].shape) if first_key else "?"
        raise RuntimeError(
            f"STALE CHECKPOINT at {ckpt}: weights are shaped {found_shape} "
            f"(likely from an older/smaller version of this dataset), but the "
            f"CURRENT {ds.name} has n_entities={ds.n_entities}, "
            f"n_relations={ds.n_relations}. This checkpoint must be regenerated "
            f"-- retrain this (model, dataset) pair for at least seed 0.") from e
    model.to(device).eval()

    ExpCls = getattr(X, EXPLAINER_MAP[mname])
    explainer = ExpCls(model, ds, device=device)
    evaluator = X.QualitativeEvaluator()
    i2e = {v: k for k, v in ds.entity2id.items()}
    i2r = {v: k for k, v in ds.relation2id.items()}

    triples = pick_triples(model, ds, n, device)
    rows = []
    for (h, r, t) in triples:
        exp = explainer.explain_triple(i2e[h], i2r[r], i2e[t])
        m = evaluator.evaluate_explanation(exp)
        m["ablation_faithfulness"] = ablation_faithfulness(
            model, exp,
            torch.tensor([h], device=device),
            torch.tensor([r], device=device),
            torch.tensor([t], device=device))
        rows.append(m)

    def mean(k):
        v = [r[k] for r in rows if r.get(k) is not None]
        return float(np.mean(v)) if v else None
    # one worked example for the paper
    h0, r0, t0 = triples[0]
    ex = explainer.explain_triple(i2e[h0], i2r[r0], i2e[t0])
    example = {"head": i2e[h0], "relation": i2r[r0], "tail": i2e[t0],
               "score": ex.get("total_score"),
               "top_factors": ex.get("top_factors", ex.get("top_dim_contributions"))[:3]
               if (ex.get("top_factors") or ex.get("top_dim_contributions")) else None}
    return {"model": mname, "dataset": ds.name, "n": len(rows),
            "ablation_faithfulness": mean("ablation_faithfulness"),
            "faithfulness_heuristic": mean("faithfulness"),
            "interpretability": mean("interpretability"),
            "granularity": mean("granularity"),
            "overall": mean("overall_score"), "example": example}


def load_model_mrr(results_csv, dataset_key):
    """Mean MRR per model on this dataset, from the results CSV, so we can flag
    models that did not learn — faithfulness on an unlearned model is meaningless.

    Handles the name mismatch between the model REGISTRY keys (e.g. 'TensorCP',
    'TensorTucker' — what --models and checkpoints use) and the CSV's display
    names (e.g. 'Tensor-CP', 'Tensor-Tucker' — hyphenated). Both forms are keyed.
    """
    import csv as _csv
    from collections import defaultdict as _dd
    import statistics as _st

    def norm(name):
        # collapse to a canonical form: lowercase, strip hyphens/underscores/spaces
        return name.lower().replace("-", "").replace("_", "").replace(" ", "")

    mrr = _dd(list)
    n_rows = 0
    try:
        for r in _csv.DictReader(open(results_csv)):
            n_rows += 1
            if r.get("dataset") == dataset_key:
                try:
                    mrr[norm(r["model"])].append(float(r["mrr"]))
                except Exception:
                    pass
    except Exception as e:
        print(f"[!!] Could not read --results-csv '{results_csv}': "
              f"{type(e).__name__}: {e}. Every model will show MRR=None and be "
              f"flagged 'NO' — pass the correct path with --results-csv.")
        return {}, norm
    if n_rows == 0:
        print(f"[!!] --results-csv '{results_csv}' is EMPTY (0 rows). "
              f"Every model will show MRR=None. Point --results-csv at your "
              f"authoritative local CSV.")
    elif not mrr:
        print(f"[!!] --results-csv '{results_csv}' has {n_rows} rows but NONE "
              f"match dataset='{dataset_key}'. Check the dataset name matches "
              f"the CSV's 'dataset' column exactly.")
    # return keyed by NORMALISED name; callers look up with norm() too
    return {k: _st.mean(v) for k, v in mrr.items() if v}, norm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--models", nargs="+",
                    default=["TensorCP", "TensorTucker", "DistMult",
                             "ComplEx", "TransE", "RotatE"])
    ap.add_argument("--ckpt-dir",
                    default=os.environ.get("RIMC_CKPT_DIR"),
                    help="Checkpoint directory. REQUIRED (via this flag or "
                         "$RIMC_CKPT_DIR) -- no silent /tmp fallback, because "
                         "/tmp clearing on reboot has already caused checkpoint "
                         "loss once in this project.")
    ap.add_argument("--n-triples", type=int, default=100)
    ap.add_argument("--out", default="xai_results")
    ap.add_argument("--results-csv",
                    default=os.environ.get("RIMC_LOCAL_DIR", "/tmp/rimc_local")
                            + "/all_results.csv",
                    help="results CSV, to read each model's MRR for conditioning "
                         "(defaults to the LOCAL authoritative CSV).")
    ap.add_argument("--min-mrr", type=float, default=0.05,
                    help="models below this MRR are flagged; faithfulness on an "
                         "unlearned model is not meaningful")
    args = ap.parse_args()

    if not args.ckpt_dir:
        raise SystemExit(
            "No checkpoint directory specified. Pass --ckpt-dir or set "
            "$RIMC_CKPT_DIR to a PERSISTENT path (not /tmp -- /tmp clearing on "
            "reboot has already caused checkpoint loss once in this project).\n"
            "  export RIMC_CKPT_DIR=~/rimc_checkpoints")

    print(f"[results-csv] using: {args.results_csv}")
    print(f"[ckpt-dir] using: {args.ckpt_dir}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = load_ds(args.dataset)
    model_mrr, _norm = load_model_mrr(args.results_csv, args.dataset)
    print(f"[dataset] {ds.name}: {ds.n_entities} entities, "
          f"{ds.n_relations} relations, {len(ds.test)} test triples")

    results = []
    missing, stale = [], []
    for m in args.models:
        try:
            row = run_model(m, ds, args.ckpt_dir, args.n_triples, device)
            row["mrr"] = model_mrr.get(_norm(m))
            row["learned"] = (row["mrr"] is not None and row["mrr"] >= args.min_mrr)
            results.append(row)
            flag = "" if row["learned"] else "  [!] LOW/NO MRR - faithfulness NOT meaningful"
            print(f"[ok] {m}: MRR={row['mrr']}, "
                  f"ablation-faithfulness={row['ablation_faithfulness']}{flag}")
        except FileNotFoundError:
            print(f"[skip] {m}: no checkpoint in {args.ckpt_dir} "
                  f"(looked for {m}_{getattr(ds,'ckpt_key',ds.name)}_seed0.pt)")
            missing.append(m)
        except RuntimeError as e:
            if "STALE CHECKPOINT" in str(e):
                print(f"[skip] {m}: {e}")   # clean one-line message, no traceback
                stale.append(m)
            else:
                import traceback
                print(f"[skip] {m}: {type(e).__name__}: {e}")
                traceback.print_exc()
        except Exception as e:
            import traceback
            print(f"[skip] {m}: {type(e).__name__}: {e}")
            traceback.print_exc()

    if missing or stale:
        print(f"\n[summary for {ds.name}] "
              f"{len(missing)} missing checkpoint(s): {missing or 'none'}; "
              f"{len(stale)} stale (wrong-size) checkpoint(s): {stale or 'none'}.")
        if missing or stale:
            print(f"  -> retrain these for seed 0 on {ds.name} to enable XAI: "
                  f"{sorted(set(missing) | set(stale))}")

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"xai_{ds.name}.json").write_text(json.dumps(results, indent=2))

    # Table conditions faithfulness on whether the model LEARNED the dataset.
    # A model with low/no MRR cannot have a meaningful faithfulness score.
    lines = ["| Model | MRR | Learned? | Ablation-Faith | Interpretability | Overall |",
             "|---|---|---|---|---|---|"]
    # sort: learned models first (by faithfulness), then unlearned
    def sort_key(x):
        return (1 if x.get("learned") else 0, x["ablation_faithfulness"] or 0)
    for r in sorted(results, key=sort_key, reverse=True):
        f = lambda x: f"{x:.3f}" if isinstance(x, float) else "—"
        learned = "yes" if r.get("learned") else "**NO**"
        lines.append(f"| {r['model']} | {f(r.get('mrr'))} | {learned} | "
                     f"{f(r['ablation_faithfulness'])} | "
                     f"{f(r['interpretability'])} | {f(r['overall'])} |")
    lines.append("")
    lines.append("*Faithfulness is only meaningful for models that learned the "
                 "dataset (MRR above threshold). Rows marked NO should be excluded "
                 "from faithfulness conclusions.*")
    (out / f"xai_{ds.name}_table.md").write_text("\n".join(lines))
    print("\n".join(lines))

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ms = [r["model"] for r in results]
        fa = [r["ablation_faithfulness"] or 0 for r in results]
        ip = [r["interpretability"] or 0 for r in results]
        x = np.arange(len(ms)); w = 0.38
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(x - w/2, fa, w, label="Ablation faithfulness")
        ax.bar(x + w/2, ip, w, label="Interpretability")
        ax.set_xticks(x); ax.set_xticklabels(ms, rotation=30, ha="right")
        ax.set_ylim(0, 1); ax.set_ylabel("score")
        ax.set_title(f"XAI: faithfulness vs interpretability — {ds.name}")
        ax.legend(); fig.tight_layout()
        fig.savefig(out / f"xai_{ds.name}.png", dpi=150)
        print(f"[figure] {out}/xai_{ds.name}.png")
    except Exception as e:
        print(f"[figure skipped] {e}")


if __name__ == "__main__":
    main()
