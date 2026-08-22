"""
Create a scientifically-defensible subsample of the large driving_scene KG.

Method: ENTITY-INDUCED SUBGRAPH via BFS expansion from high-degree seeds.
This keeps a COHERENT, CONNECTED piece of the real graph — every retained entity
keeps its true neighbourhood — rather than randomly deleting triples (which would
orphan entities and destroy relational structure). The result is a real sub-KG
you can defend to a reviewer as "a connected subgraph of driving_scene".

Usage:
    python subsample_driving_scene.py --target-entities 8000

Then run the sweep on 'driving_scene_sub' (place the output where your loader
expects processed datasets, or point the loader at it).
"""
import argparse, random
from collections import defaultdict, deque
from pathlib import Path
import numpy as np

def load_triples(path):
    # Expect a triples file: whitespace or tab separated h r t (ids or strings).
    trips = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                trips.append((parts[0], parts[1], parts[2]))
    return trips

def bfs_entity_subgraph(triples, target_entities, seed=0):
    random.seed(seed)
    # adjacency (undirected for expansion) + degree
    nbrs = defaultdict(set)
    deg = defaultdict(int)
    for h, r, t in triples:
        nbrs[h].add(t); nbrs[t].add(h)
        deg[h] += 1; deg[t] += 1
    # seed from the highest-degree nodes (the graph "core")
    seeds = sorted(deg, key=deg.get, reverse=True)[:16]
    keep = set()
    q = deque(seeds)
    while q and len(keep) < target_entities:
        e = q.popleft()
        if e in keep:
            continue
        keep.add(e)
        # expand to neighbours, higher-degree first for a dense core
        for n in sorted(nbrs[e], key=deg.get, reverse=True):
            if n not in keep:
                q.append(n)
    # keep only triples fully inside the retained entity set
    sub = [(h, r, t) for h, r, t in triples if h in keep and t in keep]
    return sub, keep

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/driving_scene/train.txt",
                    help="path to driving_scene triples (h r t per line)")
    ap.add_argument("--outdir", default="data/driving_scene_sub")
    ap.add_argument("--target-entities", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    trips = load_triples(args.input)
    print(f"loaded {len(trips):,} triples")
    sub, keep = bfs_entity_subgraph(trips, args.target_entities, args.seed)
    rels = {r for _, r, _ in sub}
    print(f"subgraph: {len(keep):,} entities, {len(rels)} relations, "
          f"{len(sub):,} triples")

    # split 80/10/10 by triples (standard); keep splits disjoint
    random.seed(args.seed); random.shuffle(sub)
    n = len(sub); n_tr = int(0.8*n); n_va = int(0.1*n)
    train, valid, test = sub[:n_tr], sub[n_tr:n_tr+n_va], sub[n_tr+n_va:]

    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    for name, split in [("train", train), ("valid", valid), ("test", test)]:
        with open(out / f"{name}.txt", "w") as f:
            for h, r, t in split:
                f.write(f"{h}\t{r}\t{t}\n")
    print(f"wrote {args.outdir}/(train,valid,test).txt  "
          f"[{len(train)}/{len(valid)}/{len(test)}]")
    print("\nReport this honestly as: 'a BFS-induced connected subgraph of "
          "driving_scene (~{} entities), used for the compute-heavy models; "
          "fast models were run on the full graph.'".format(len(keep)))

if __name__ == "__main__":
    main()
