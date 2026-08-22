"""
diagnose_distmult.py — pinpoint why DistMult freezes at loss=1.3650, MRR=0 on
FB15k-237 / WN18RR but works on UMLS.

Run from the project root on the machine with torch + the real datasets:
    python diagnose_distmult.py --dataset fb15k_237
    python diagnose_distmult.py --dataset umls        # known-good baseline

It trains DistMult for a handful of batches and prints, at each stage, the
quantities that would explain a frozen loss. Compare the fb15k_237 output
against umls: whichever check first differs is the bug.

No changes to your codebase — this only imports and probes.
"""
import argparse, numpy as np, torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="fb15k_237")
    ap.add_argument("--n_batches", type=int, default=5)
    args = ap.parse_args()

    from run_experiments import load_dataset            # your loader
    from evaluation.trainer import KGDataset, Trainer
    from models.kg_models import get_model

    ds = load_dataset(args.dataset)                      # dict
    kg = KGDataset(ds)
    print(f"\n[{args.dataset}] n_entities={kg.n_entities} n_relations={kg.n_relations} "
          f"train={len(kg.train)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model("DistMult", kg.n_entities, kg.n_relations, dim=100).to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    bs, k_neg = 256, 32
    train = kg.train.copy(); np.random.shuffle(train)

    for b in range(args.n_batches):
        batch = train[b*bs:(b+1)*bs]
        h = torch.tensor(batch[:,0], device=device)
        r = torch.tensor(batch[:,1], device=device)
        t = torch.tensor(batch[:,2], device=device)

        # ---- CHECK 1: negative sampling actually returns negatives ----
        neg = kg.get_negative_samples(batch, k_neg)
        print(f"\n--- batch {b} ---")
        print(f"  [1] neg batch shape: {getattr(neg,'shape',None)}  "
              f"(expect ~({len(batch)*k_neg}, 3))")
        if neg is None or len(neg) == 0:
            print("  >>> NEG SAMPLING RETURNS EMPTY -> every batch skipped -> "
                  "frozen loss. This is the bug.")
            return

        # ---- CHECK 2: are corrupted entities in-range and actually different? ----
        neg = np.asarray(neg)
        oob = ((neg[:,0] >= kg.n_entities) | (neg[:,2] >= kg.n_entities) |
               (neg[:,0] < 0) | (neg[:,2] < 0)).sum()
        base = np.tile(batch, (k_neg,1))
        changed = (neg[:, [0,2]] != base[:, [0,2]]).any(axis=1).mean()
        print(f"  [2] out-of-range corrupted ids: {oob}  (expect 0)")
        print(f"      fraction of negatives actually changed: {changed:.2f}  "
              f"(expect ~1.0; near 0 => negatives == positives => zero gradient)")

        # ---- CHECK 3: score spread (all-equal scores => ties => MRR 0) ----
        nh = torch.tensor(neg[:,0], device=device)
        nr = torch.tensor(neg[:,1], device=device)
        nt = torch.tensor(neg[:,2], device=device)
        pos = model.score(h, r, t) if hasattr(model,"score") else model(h,r,t)
        negs = model.score(nh, nr, nt) if hasattr(model,"score") else model(nh,nr,nt)
        print(f"  [3] pos score mean={pos.mean().item():+.4f} std={pos.std().item():.4f}; "
              f"neg mean={negs.mean().item():+.4f} std={negs.std().item():.4f}")
        print(f"      pos-neg gap={pos.mean().item()-negs.mean().item():+.4f}  "
              f"(if ~0 with tiny std, scores are degenerate)")

        # ---- CHECK 4: loss + gradient norm (frozen loss => grad ~ 0) ----
        pos_lab = torch.ones_like(pos); neg_lab = torch.zeros_like(negs)
        scores = torch.cat([pos, negs]); labels = torch.cat([pos_lab, neg_lab])
        loss = torch.nn.functional.binary_cross_entropy_with_logits(scores, labels)
        opt.zero_grad(); loss.backward()
        gnorm = torch.sqrt(sum((p.grad**2).sum() for p in model.parameters()
                               if p.grad is not None)).item()
        print(f"  [4] loss={loss.item():.4f}  grad_norm={gnorm:.3e}  "
              f"(grad_norm ~0 => nothing learns => frozen)")
        opt.step()

    print("\nInterpretation:")
    print("  - CHECK 1 empty        => negative sampler fails on large n_entities.")
    print("  - CHECK 2 changed~0    => negatives equal positives (bad corruption).")
    print("  - CHECK 3 gap~0,std~0  => embeddings/scores collapsed (init or dtype).")
    print("  - CHECK 4 grad_norm~0  => confirms no learning signal reaches weights.")
    print("  Compare fb15k_237 vs umls; first differing check localises the bug.")

if __name__ == "__main__":
    main()
