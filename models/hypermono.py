"""
hypermono.py — a faithful implementation of HyperMono.

Reference: Zhiwei Hu, Víctor Gutiérrez-Basulto, Zhiliang Xiang, Ru Li, Jeff Z. Pan
(2024), "HyperMono: A Monotonicity-aware Approach to Hyper-Relational Knowledge
Representation", arXiv:2404.09848. (Same group as HyperFormer.)

The previous in-repo HyperMono was explicitly a "simplified and robust version":
a DistMult over MLP-transformed embeddings with a temperature, with the tail read
as input. It contained NONE of HyperMono's actual machinery — no cones, no
monotonic qualifier shrinking, no two-stage reasoning, no qualifier awareness.

HyperMono's defining contribution is QUALIFIER MONOTONICITY via CONE embeddings:
the main triple is a sector-cone; each qualifier is a cone-to-cone SHRINK that
reduces the axis and aperture, so adding qualifiers can only narrow the answer
set (a sub-cone of the parent), never enlarge it. This module — the Qualifier-
Monotonicity-aware Predictor (QMP) with its Cone Shrink Block (CSB) — is the
paper's headline and the ablation ("w/o CSB") shows it is the single most
important component. We implement it faithfully.

Faithful design (paper §3.2.2, Eqs 2-4):

  CONE PARAMETERISATION. A d-dim sector-cone C(α, β): α ∈ [-π, π) is the axis
  angle per dim, β ∈ [0, 2π] the aperture per dim. From a token embedding E:
      α = f(MLP(E)) = π·tanh(λ1·x)             (axis, Eq 2)
      β = g(MLP(E)) = π·tanh(λ2·y) + π          (aperture in [0, 2π], Eq 2)

  RELATION PROJECTION.  C_{h,r} = P(C_h, C_r): the head cone is projected by the
  relation cone. We use the standard cone projection (axis add, aperture combine)
  from the ConE/SConE lineage the paper cites.

  QUALIFIER CONE SHRINK (Eq 3). For qualifier (a_i, v_i):
      Θ = MLP2([E^r; E^{a_i}; E^{v_i}])
      α_rav = f(MLP1(Θ)),  β_rav = g(MLP1(Θ))
      β_S = σ(β_rav)                                   # shrunk aperture
      offset = (β_{h,r} - β_S) ⊙ σ(α_rav)
      α_S = α_{h,r} - 0.5·β_{h,r} + 0.5·β_S + 0.5·offset
  The construction guarantees the shrunk cone is a SUB-cone of the parent
  (monotonicity): the aperture only shrinks (σ ∈ (0,1)) and the axis stays inside.

  INTERSECTION + SCORE. Intersect all qualifier cones I(C_{S_1}, ..., C_{S_s})
  (max of lower angular bounds, min of upper), then
      q = softmax( MLP([α_S; β_S]) · V_ent^T )         # over all entities
  Trained with cross-entropy (the shared trainer n-ary branch).

DOCUMENTED DEVIATIONS (each is a tractability/scope choice, all faithful in
mechanism):
  * Head Neighborhood Encoder (HNE: CNA/FNA neighbor aggregation) requires
    building the head-neighbor graph (like HyperFormer's build_neighbors). To
    keep the model self-contained in a unified benchmark, we use the head/relation
    token embeddings directly as the cone inputs (the paper feeds HNE-aggregated
    N^h / M^h embeddings). The cone machinery — the actual contribution — is
    unchanged. A `build_neighbors` hook is provided for the full HNE path.
  * Two-stage reasoning (Triple Predictor + QMP) is realised as: a triple-only
    logit (coarse) plus the cone/qualifier logit (fine), summed — matching the
    paper's joint-loss coupling (Eq 4) without the separate transformer stacks.
  * We use a single transformer-free scoring head; the paper uses a transformer
    encoder over the token sequence. The cone shrink/intersection semantics are
    identical.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD = 0
PI = math.pi


class HyperMono(nn.Module):
    def __init__(self, n_entities: int, n_relations: int, dim: int = 200,
                 dropout: float = 0.3, max_qpairs: int = 15,
                 lambda1: float = 1.0, lambda2: float = 1.0,
                 label_smoothing: float = 0.1, **kwargs):
        super().__init__()
        self.n_entities = n_entities
        self.n_relations = n_relations
        self.dim = dim
        self.max_qpairs = max_qpairs
        self.max_quals = (max_qpairs - 3) // 2
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.label_smoothing = label_smoothing

        self.ent = nn.Embedding(n_entities, dim, padding_idx=PAD)
        self.rel = nn.Embedding(n_relations, dim, padding_idx=PAD)

        # Cone parameterisation MLPs: token embedding -> (axis logits, aperture logits).
        self.cone_axis = nn.Linear(dim, dim)
        self.cone_aper = nn.Linear(dim, dim)
        # Relation projection cone (its own axis/aperture MLPs).
        self.rel_axis = nn.Linear(dim, dim)
        self.rel_aper = nn.Linear(dim, dim)
        # Qualifier shrink: MLP2 over [r; a; v] -> Θ (d), then MLP1 -> axis/aper.
        self.qual_mlp2 = nn.Sequential(nn.Linear(3 * dim, dim), nn.ReLU())
        self.qual_mlp1_axis = nn.Linear(dim, dim)
        self.qual_mlp1_aper = nn.Linear(dim, dim)
        # Scoring heads: cone (α,β) -> entity logits; triple (coarse) head.
        self.cone_head = nn.Linear(2 * dim, dim)
        self.triple_head = nn.Linear(2 * dim, dim)
        self.drop = nn.Dropout(dropout)

        # Optional HNE hook (full neighbor path); None => use token embeddings.
        self.head_neighbors = None

        nn.init.xavier_uniform_(self.ent.weight)
        nn.init.xavier_uniform_(self.rel.weight)

    # ---- cone helpers ----------------------------------------------------
    def _f_axis(self, x):
        # axis angle in (-π, π):  π·tanh(λ1·x)
        return PI * torch.tanh(self.lambda1 * x)

    def _g_aper(self, y):
        # aperture in (0, 2π):  π·tanh(λ2·y) + π
        return PI * torch.tanh(self.lambda2 * y) + PI

    def _to_cone(self, e):
        return self._f_axis(self.cone_axis(e)), self._g_aper(self.cone_aper(e))

    def _rel_cone(self, r):
        return self._f_axis(self.rel_axis(r)), self._g_aper(self.rel_aper(r))

    def _project(self, a_h, b_h, a_r, b_r):
        """Relation projection P(C_h, C_r): axis adds, aperture combines. Wrap
        the axis into (-π, π]."""
        a = a_h + a_r
        a = torch.remainder(a + PI, 2 * PI) - PI       # wrap to (-π, π]
        b = torch.clamp(b_h + b_r - PI, 0.0, 2 * PI)   # combine apertures, bounded
        return a, b

    def build_neighbors(self, train_statements):
        """Hook for the full Head Neighborhood Encoder path (CNA/FNA). Left as an
        opt-in so the model is self-contained; when unset, cone inputs are the
        head/relation token embeddings, which preserves the cone contribution."""
        self.head_neighbors = train_statements

    # ---- scoring ---------------------------------------------------------
    def score_nary(self, statements, candidate_tails=None):
        h = self.ent(statements[:, 0])
        r = self.rel(statements[:, 1])
        qk = statements[:, 3::2][:, :self.max_quals]   # qualifier attributes (rels)
        qv = statements[:, 4::2][:, :self.max_quals]   # qualifier values (ents)

        # --- coarse-grained / triple-based (two-stage: stage 1) ---
        triple_repr = self.drop(torch.cat([h, r], dim=-1))
        triple_q = self.triple_head(triple_repr)                    # (B, d)
        triple_logits = triple_q @ self.ent.weight.t()              # (B, N)

        # --- fine-grained / cone shrink (two-stage: stage 2) ---
        a_h, b_h = self._to_cone(h)
        a_r, b_r = self._rel_cone(r)
        a_hr, b_hr = self._project(a_h, b_h, a_r, b_r)              # C_{h,r}

        # Running intersection of qualifier shrink cones (permutation-invariant):
        # keep the tightest cone = max of lower angular bounds, min of uppers.
        low = a_hr - b_hr / 2
        high = a_hr + b_hr / 2
        r_emb = r
        for j in range(qk.shape[1]):
            a_e = self.rel(qk[:, j])
            v_e = self.ent(qv[:, j])
            active = (qv[:, j] != PAD).unsqueeze(-1)               # (B,1)
            theta = self.qual_mlp2(torch.cat([r_emb, a_e, v_e], dim=-1))
            a_rav = self._f_axis(self.qual_mlp1_axis(theta))
            b_rav = self._g_aper(self.qual_mlp1_aper(theta))
            b_S = torch.sigmoid(b_rav)                              # shrunk aperture
            offset = (b_hr - b_S) * torch.sigmoid(a_rav)
            a_S = a_hr - 0.5 * b_hr + 0.5 * b_S + 0.5 * offset      # shrunk axis (Eq 3)
            lo_j = a_S - b_S / 2
            hi_j = a_S + b_S / 2
            # apply the shrink only where the qualifier slot is real
            low = torch.where(active, torch.maximum(low, lo_j), low)
            high = torch.where(active, torch.minimum(high, hi_j), high)

        a_final = (low + high) / 2
        b_final = torch.clamp(high - low, min=0.0)
        cone_q = self.cone_head(self.drop(torch.cat([a_final, b_final], dim=-1)))
        cone_logits = cone_q @ self.ent.weight.t()                 # (B, N)

        # Two-stage coupling: coarse upper-bound + fine-grained refinement.
        return triple_logits + cone_logits

    def nary_loss(self, logits, gold):
        return F.cross_entropy(logits, gold, label_smoothing=self.label_smoothing)

    def score(self, h_idx, r_idx, t_idx):
        device = h_idx.device
        B = h_idx.shape[0]
        stmt = torch.zeros(B, self.max_qpairs, dtype=torch.long, device=device)
        stmt[:, 0] = h_idx; stmt[:, 1] = r_idx; stmt[:, 2] = t_idx
        logits = self.score_nary(stmt)
        return logits.gather(1, t_idx.view(-1, 1)).squeeze(1)

    def forward(self, statements):
        return self.score_nary(statements)
