"""
Merge missing seed-rows back into the working results CSV from a backup, for
ONLY the specific (model, dataset) cells given -- never touches anything else.

Use case: --no_resume during a targeted checkpoint retrain replaces a cell's
full seed history with just the one freshly-trained seed. If a backup (e.g.
results/placeholder_results.csv) still has the other seeds, this restores them
without duplicating or disturbing any row that already exists.

Usage:
    python merge_missing_seeds.py \
        --working /tmp/rimc_local/all_results.csv \
        --backup results/placeholder_results.csv \
        --models DistMult ComplEx TransE RotatE \
        --datasets oro_orka ros_node driving_scene_sub
"""
import argparse, csv
from pathlib import Path


def load(path):
    rows = list(csv.DictReader(open(path)))
    return rows, (rows[0].keys() if rows else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--working", required=True)
    ap.add_argument("--backup", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    args = ap.parse_args()

    work_rows, fieldnames = load(args.working)
    back_rows, back_fields = load(args.backup)
    fieldnames = fieldnames or back_fields

    key = lambda r: (r["model"], r["dataset"], r["seed"])
    existing = {key(r) for r in work_rows}
    models, datasets = set(args.models), set(args.datasets)

    added = 0
    for r in back_rows:
        if r["model"] in models and r["dataset"] in datasets and key(r) not in existing:
            work_rows.append(r)
            existing.add(key(r))
            added += 1

    work_rows.sort(key=lambda r: (r["model"], r["dataset"], int(r["seed"])))
    with open(args.working, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(work_rows)

    print(f"Added {added} rows. Total rows now: {len(work_rows)}")
    print("\nVerify per-cell seed counts:")
    from collections import Counter
    c = Counter((r["model"], r["dataset"]) for r in work_rows
                if r["model"] in models and r["dataset"] in datasets)
    for k, v in sorted(c.items()):
        print(f"  {k[0]:14s} {k[1]:18s} {v} seed(s)")


if __name__ == "__main__":
    main()
