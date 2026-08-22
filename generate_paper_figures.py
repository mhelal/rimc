"""
Generate all figures for the RIMC paper from the released results file.

IMPORTANT -- model-name normalisation:
The results CSV contains TWO names for the same model, accumulated across
sessions: the display name written by the figure/table pipeline
("Tensor-CP", "Tensor-Tucker", "R-GCN") and the registry key used by the
training harness ("TensorCP", "TensorTucker", "RGCN"). An earlier version of
this script queried only the registry keys, matched only the handful of rows
written under those names (driving_scene_sub only), and silently plotted ZERO
for every other dataset. This script canonicalises names first and then
de-duplicates on (model, dataset, seed), so every cell resolves to its full
5-seed set regardless of which name variant a row was written under.

Usage:
    python generate_paper_figures.py --results all_results.csv --outdir figures
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Word (and most Office versions) renders matplotlib SVG most reliably when text
# is converted to vector paths rather than left as <text> elements referencing a
# font that may be absent on the machine opening the document. 'path' trades
# text-selectability for guaranteed correct appearance -- the right trade for a
# figure destined for a submitted manuscript.
matplotlib.rcParams["svg.fonttype"] = "path"

# Formats written for every figure. RIMC accepts pdf, eps, ai, svg or wmf for
# line/combination figures (its section 10); SVG is the one Word inserts natively.
SAVE_FORMATS = ("pdf", "svg")


def _save(fig, outdir, stem, formats=None):
    """Write one figure in every requested vector format."""
    for ext in (formats or SAVE_FORMATS):
        fig.savefig(outdir / f"{stem}.{ext}", format=ext, bbox_inches="tight")
    plt.close(fig)


CANONICAL_NAMES = {
    "Tensor-CP": "TensorCP",
    "Tensor-Tucker": "TensorTucker",
    "R-GCN": "RGCN",
}

DATASET_LABELS = {
    "umls": "UMLS", "fb15k_237": "FB15k-237", "wn18rr": "WN18RR",
    "oro_orka": "ORO/ORKA", "ros_node": "ROS-node",
    "driving_scene_sub": "Driving-scene",
}


def load_results(path):
    df = pd.read_csv(path)
    df["model"] = df["model"].replace(CANONICAL_NAMES)
    n_before = len(df)
    df = df.drop_duplicates(subset=["model", "dataset", "seed"], keep="last")
    if n_before != len(df):
        print(f"[normalise] {n_before} -> {len(df)} rows after canonicalising "
              f"model names and de-duplicating (model, dataset, seed).")
    return df


def cell(df, model, dataset):
    """Mean MRR and seed count for a (model, dataset) cell; NaN if absent."""
    sub = df[(df["model"] == model) & (df["dataset"] == dataset)]
    return (sub["mrr"].mean(), len(sub)) if len(sub) else (float("nan"), 0)


def _warn_missing(name, model, dataset, n):
    if n == 0:
        print(f"[{name}] WARNING: no rows for {model}/{dataset} -- plotted as "
              f"missing, not zero. Check model-name spelling in the CSV.")




def _place_labels(ax, xs, ys, labels, fontsize=9):
    """Place point labels without overlap, using pure matplotlib.

    Draws each label, measures its rendered bounding box in display coordinates,
    and nudges colliding labels vertically until they separate (bounded number of
    passes). This avoids an external dependency such as adjustText while fixing
    the collisions that occur when two models sit at nearly the same coordinates
    (e.g. ComplEx and DistMult), and keeps labels inside the axes.
    """
    fig = ax.figure
    fig.canvas.draw()                     # need a renderer for bbox measurement
    renderer = fig.canvas.get_renderer()

    texts = []
    for x, y, lab in zip(xs, ys, labels):
        texts.append(ax.annotate(lab, (x, y), textcoords="offset points",
                                 xytext=(7, 4), fontsize=fontsize,
                                 annotation_clip=False))

    for _ in range(60):                   # bounded iterations; converges quickly
        fig.canvas.draw()
        boxes = [t.get_window_extent(renderer=renderer) for t in texts]
        moved = False
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                if boxes[i].overlaps(boxes[j]):
                    # push the lower label further down, the upper one further up
                    lo, hi = (i, j) if boxes[i].y0 < boxes[j].y0 else (j, i)
                    for t, dy in ((texts[lo], -2.0), (texts[hi], 2.0)):
                        ox, oy = t.get_position() if isinstance(t.get_position(), tuple) else (7, 4)
                        dx0, dy0 = t.xyann
                        t.xyann = (dx0, dy0 + dy)
                    moved = True
        if not moved:
            break
    return texts


def fig1_ranking_reversal(df, outdir):
    """Headline figure: the same models on a standard benchmark vs a small
    sparse robotics graph, showing the rank inversion."""
    models = ["TransE", "RotatE", "TensorTucker", "TensorCP", "DistMult", "ComplEx"]
    std_ds, robo_ds = "wn18rr", "oro_orka"
    std, robo = [], []
    for m in models:
        v, n = cell(df, m, std_ds); _warn_missing("fig1", m, std_ds, n); std.append(v)
        v, n = cell(df, m, robo_ds); _warn_missing("fig1", m, robo_ds, n); robo.append(v)

    x = np.arange(len(models)); w = 0.38
    fig, ax = plt.subplots(figsize=(9, 5.0))
    b1 = ax.bar(x - w/2, std, w, label=f"Standard benchmark ({DATASET_LABELS[std_ds]})")
    b2 = ax.bar(x + w/2, robo, w, label=f"Robotics graph ({DATASET_LABELS[robo_ds]})")
    # Annotate values so near-zero bars read as genuinely near-zero, not missing.
    # Rotate labels and add headroom so adjacent short bars do not crowd.
    finite = [v for v in std + robo if not np.isnan(v)]
    ymax = max(finite) if finite else 1.0
    ax.set_ylim(0, ymax * 1.28)          # headroom so the tallest label clears the frame
    for bars, vals in ((b1, std), (b2, robo)):
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width()/2, v + ymax * 0.02,
                        f"{v:.3f}", ha="center", va="bottom",
                        fontsize=7, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(models, rotation=20, ha="right")
    ax.set_ylabel("Mean reciprocal rank (MRR)")
    ax.set_title("Model ranking reverses on small, sparse robotics graphs")
    ax.legend(loc="upper left", framealpha=0.95)
    fig.tight_layout()
    _save(fig, outdir, "fig1_ranking_reversal")


def fig2_standard_heatmap(df, outdir):
    order = ["umls", "fb15k_237", "wn18rr"]
    pivot = df[df["dataset"].isin(order)].pivot_table(
        index="model", columns="dataset", values="mrr", aggfunc="mean")
    pivot = pivot.reindex(columns=order).sort_values("wn18rr", ascending=False)
    fig, ax = plt.subplots(figsize=(6, max(4, 0.36 * len(pivot))))
    im = ax.imshow(pivot.values, cmap="viridis", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([DATASET_LABELS[d] for d in order])
    ax.set_yticks(range(len(pivot.index))); ax.set_yticklabels(pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if v < 0.6 else "black", fontsize=8)
    fig.colorbar(im, label="MRR")
    ax.set_title("Standard-benchmark MRR by model and dataset")
    fig.tight_layout()
    _save(fig, outdir, "fig2_standard_heatmap")


def fig3_robotics_reconvergence(df, outdir):
    models = ["TransE", "RotatE", "TensorTucker", "DistMult", "ComplEx", "TensorCP"]
    datasets = ["oro_orka", "ros_node", "driving_scene_sub"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in models:
        vals = [cell(df, m, d)[0] for d in datasets]
        ax.plot([DATASET_LABELS[d] for d in datasets], vals, marker="o", label=m)
    ax.set_ylabel("MRR")
    ax.set_xlabel("Robotics knowledge graph (increasing scale and per-relation density)")
    ax.set_title("Robotics ranking partially reconverges as graph scale increases")
    ax.legend(fontsize=8, ncol=2); fig.tight_layout()
    _save(fig, outdir, "fig3_robotics_scale_reconvergence")


def fig4_accuracy_vs_faithfulness(outdir, xai_path):
    if not Path(xai_path).exists():
        print(f"[fig4] skipped: {xai_path} not found")
        return
    xai = {r["model"]: r for r in json.load(open(xai_path))}
    models = [m for m in xai if xai[m].get("mrr") is not None]
    if not models:
        print("[fig4] skipped: no models with a recorded MRR in the XAI output")
        return
    mrr = [xai[m]["mrr"] for m in models]
    faith = [xai[m]["ablation_faithfulness"] for m in models]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.scatter(mrr, faith, s=90, zorder=3)
    ax.set_xlabel("MRR (predictive accuracy)")
    ax.set_ylabel("Ablation-faithfulness (explanation reliability)")
    ax.set_title("Accuracy and explanation faithfulness are distinct axes")
    # widen the data limits before labelling so right-edge labels (e.g. TransE)
    # are not clipped by the frame
    ax.margins(x=0.18, y=0.12)
    _place_labels(ax, mrr, faith, models, fontsize=9)
    fig.tight_layout()
    _save(fig, outdir, "fig4_accuracy_vs_faithfulness")


def fig5_nary_family(df, outdir):
    """n-ary / hyper-relational family across all evaluated datasets."""
    models = ["GETD", "S2S", "HyperMono", "HyperFormer", "QUAD", "GRAN",
              "HyTransformer", "HYPER2", "PolygonE", "ShrinkE"]
    datasets = ["umls", "fb15k_237", "wn18rr", "oro_orka", "ros_node"]
    data = np.full((len(models), len(datasets)), np.nan)
    for i, m in enumerate(models):
        for j, d in enumerate(datasets):
            data[i, j] = cell(df, m, d)[0]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    im = ax.imshow(data, cmap="viridis", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels([DATASET_LABELS[d] for d in datasets], rotation=20, ha="right")
    ax.set_yticks(range(len(models))); ax.set_yticklabels(models)
    for i in range(len(models)):
        for j in range(len(datasets)):
            if not np.isnan(data[i, j]):
                ax.text(j, i, f"{data[i,j]:.2f}", ha="center", va="center",
                        color="white" if data[i, j] < 0.6 else "black", fontsize=8)
    fig.colorbar(im, label="MRR")
    ax.set_title("Hyper-relational and n-ary model family")
    fig.tight_layout()
    _save(fig, outdir, "fig5_nary_family")


def fig6_cost_accuracy(df, outdir):
    if "training_time_s" not in df.columns:
        print("[fig6] skipped: no training_time_s column")
        return
    agg = df.groupby("model").agg(mrr=("mrr", "mean"),
                                  t=("training_time_s", "mean")).reset_index()
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.scatter(agg["t"], agg["mrr"], s=60, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("Mean training time per seed (s, log scale)")
    ax.set_ylabel("Mean MRR across evaluated datasets")
    ax.set_title("Cost-accuracy frontier")
    # Twenty-one labels in a small area collide badly at the default offset;
    # widen the canvas, add margins, and resolve remaining collisions iteratively.
    ax.margins(x=0.16, y=0.12)
    _place_labels(ax, list(agg["t"]), list(agg["mrr"]), list(agg["model"]),
                  fontsize=7)
    ax.grid(alpha=0.25, zorder=0)
    fig.tight_layout()
    _save(fig, outdir, "fig6_cost_accuracy_frontier")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="all_results.csv")
    ap.add_argument("--xai-dir", default=".")
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--formats", default="pdf,svg",
                    help="comma-separated vector formats to write for every "
                         "figure (e.g. 'svg' alone, or 'pdf,svg,eps'). SVG is "
                         "the format Word inserts natively; PDF is best for "
                         "LaTeX and for print-resolution proofs.")
    args = ap.parse_args()
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    global SAVE_FORMATS
    SAVE_FORMATS = tuple(f.strip() for f in args.formats.split(",") if f.strip())
    print(f"[formats] writing: {', '.join(SAVE_FORMATS)}")
    df = load_results(args.results)
    fig1_ranking_reversal(df, outdir)
    fig2_standard_heatmap(df, outdir)
    fig3_robotics_reconvergence(df, outdir)
    fig4_accuracy_vs_faithfulness(outdir, Path(args.xai_dir) / "xai_driving_scene_sub.json")
    fig5_nary_family(df, outdir)
    fig6_cost_accuracy(df, outdir)
    print(f"Figures written to {outdir}/")


if __name__ == "__main__":
    main()
