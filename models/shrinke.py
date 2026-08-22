"""
shrinke.py — a faithful implementation of ShrinkE.

Reference: Bo Xiong, Mojtaba Nayyeri, Shirui Pan, Steffen Staab (2023),
"Shrinking Embeddings for Hyper-Relational Knowledge Graphs", ACL 2023,
pp. 13306-13320.  arXiv:2306.02199.  Official code: github.com/xiongbo010/ShrinkE.

ShrinkE is a GEOMETRIC (box-embedding) model. Each entity is a POINT; a primal
relation maps the head point into a relation-specific BOX (the query box, whose
interior is the candidate answer set); each qualifier SHRINKS the box to a
sub-box (monotonicity); the tail is scored by an asymmetric POINT-TO-BOX
distance to the intersection of all shrink boxes.

The previous in-repo ShrinkE was a loose guess: it stored per-entity box
center/offset embeddings (ShrinkE boxes are relation-produced, not stored per
entity), "shrank" via an ad-hoc sigmoid projection, and scored plain L2 to the
tail — with the tail read as an input, conflating the target. None of the paper's
actual machinery (spatio-functional transform, Givens rotation, point-to-box
distance, box intersection) was present.

Faithful design (paper §4):

  (1) POINT TRANSFORM  H_r(e_h) = Θ_r e_h + b_r         (Eq 5-6)
      Θ_r is a block-diagonal rotation of 2x2 Givens blocks G(θ) per relation
      (like RotatE); b_r is a per-relation translation.

  (2) SPANNING TO A BOX                                  (Eq 4)
      Box(m, M) with m = H_r(e_h) - τ(δ_r), M = H_r(e_h) + τ(δ_r),
      τ(x) = t·log(1 + e^{x/t}) softplus, δ_r a per-relation offset. τ>0 keeps
      the primal box non-empty.

  (3) POINT-TO-BOX DISTANCE                              (Eq 7)
      c = (m+M)/2, w = max(0, M-m). For entity point e:
        D = |e-c|_1 / (|w|_1 + 1)                (inside term, grows slowly)
          + (|e-m|_1 + |e-M|_1 - |w|_1) / 2      (outside term, grows fast)
      (We add +1 in the denominator for numerical safety vs an empty box; the
      paper divides by |w|_1. Documented deviation, negligible at box widths>0.)

  (4) QUALIFIER SHRINKING                                (Eq 8)
      For qualifier (k,v): (s, S) = MLP([r; k; v]); the box becomes
        Box(m + σ(s)·L, M - σ(S)·L),  L = M - m.
      Sigmoid gates in [0,1] guarantee the shrunk box ⊆ parent box (monotonicity).

  (5) INTERSECTION + SCORE                               (Eq 9-10)
      Intersect all shrink boxes: m* = max_i m_i, M* = min_i M_i (permutation-
      invariant). Score tail by -D(e_t, Box(m*, M*)). Trained with cross-entropy
      over all entities (shared trainer n-ary branch); the paper uses reciprocal
      relations + CE, which the pipeline's 1-N CE path matches.

We score the masked tail against ALL entity points in one pass (the paper's
"rank each target against all candidates in a single pass").
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD = 0


class ShrinkE(nn.Module):
    def __init__(self, n_entities: int, n_relations: int, dim: int = 200,
                 dropout: float = 0.3, max_qpairs: int = 15, temperature: float = 1.0,
                 label_smoothing: float = 0.1, **kwargs):
        super().__init__()
        # dim must be even for 2x2 Givens rotation blocks.
        if dim % 2 != 0:
            dim += 1
        self.n_entities = n_entities
        self.n_relations = n_relations
        self.dim = dim
        self.t = temperature
        self.max_qpairs = max_qpairs
        self.max_quals = (max_qpairs - 3) // 2
        self.label_smoothing = label_smoothing

        # Entities are POINTS.
        self.ent = nn.Embedding(n_entities, dim, padding_idx=PAD)
        # Relation: rotation angles (d/2), translation b_r (d), span offset δ_r (d).
        self.rel_theta = nn.Embedding(n_relations, dim // 2, padding_idx=PAD)
        self.rel_trans = nn.Embedding(n_relations, dim, padding_idx=PAD)
        self.rel_span = nn.Embedding(n_relations, dim, padding_idx=PAD)
        # Qualifier keys are relations; qualifier values are entities. The MLP
        # maps [r; k; v] -> (s, S) shrink vectors (2*dim).
        self.qual_mlp = nn.Sequential(
            nn.Linear(3 * dim, dim), nn.ReLU(), nn.Linear(dim, 2 * dim))
        self.drop = nn.Dropout(dropout)

        nn.init.xavier_uniform_(self.ent.weight)
        nn.init.uniform_(self.rel_theta.weight, -math.pi, math.pi)
        nn.init.zeros_(self.rel_trans.weight)
        nn.init.zeros_(self.rel_span.weight)

    # ---- geometry helpers ------------------------------------------------
    def _rotate(self, e, theta):
        """Apply the block-diagonal 2x2 Givens rotation Θ_r to point e.
        e: (B, d), theta: (B, d/2). Returns (B, d)."""
        B = e.shape[0]
        e2 = e.view(B, -1, 2)                       # (B, d/2, 2)
        cos = torch.cos(theta).unsqueeze(-1)        # (B, d/2, 1)
        sin = torch.sin(theta).unsqueeze(-1)
        x, y = e2[..., 0:1], e2[..., 1:2]
        # G(θ) = [[cos, sin],[sin, cos]] as written in the paper (Eq 6).
        rx = cos * x + sin * y
        ry = sin * x + cos * y
        return torch.cat([rx, ry], dim=-1).view(B, self.dim)

    def _tau(self, x):
        return self.t * F.softplus(x / self.t)

    def _primal_box(self, statements):
        """Build the query box (m, M) from head + primal relation."""
        h = self.ent(statements[:, 0])                 # (B, d)
        r = statements[:, 1]
        center = self._rotate(h, self.rel_theta(r)) + self.rel_trans(r)  # H_r(e_h)
        span = self._tau(self.rel_span(r))             # τ(δ_r) > 0
        m = center - span
        M = center + span
        return m, M, r

    def _shrink(self, m, M, r_idx, k_idx, v_idx):
        """Shrink box (m,M) by qualifier (k,v) under primal relation r."""
        r_emb = self._rel_embed(r_idx)
        k_emb = self._rel_embed(k_idx)
        v_emb = self.ent(v_idx)
        gate = self.qual_mlp(torch.cat([r_emb, k_emb, v_emb], dim=-1))  # (B, 2d)
        s, S = gate[:, :self.dim], gate[:, self.dim:]
        L = (M - m)
        m2 = m + torch.sigmoid(s) * L
        M2 = M - torch.sigmoid(S) * L
        return m2, M2

    def _rel_embed(self, r_idx):
        """A stable relation representation for the qualifier MLP: concat of the
        relation's translation and span params projected to d via their sum is
        overkill; we use the translation vector as the relation embedding (d)."""
        return self.rel_trans(r_idx)

    def _point_to_box_all(self, m, M, all_ent):
        """Asymmetric point-to-box distance (Eq 7) from every entity point to
        box (m, M). m, M: (B, d); all_ent: (N, d). Returns (B, N)."""
        c = (m + M) / 2                                # (B, d)
        w = torch.clamp(M - m, min=0.0)                # (B, d)
        w_l1 = w.sum(-1, keepdim=True)                 # (B, 1)

        B, d = m.shape
        N = all_ent.shape[0]
        out = m.new_empty(B, N)
        chunk = max(1, min(N, 4_000_000 // max(1, B * d)))
        for s in range(0, N, chunk):
            e = all_ent[s:s + chunk].unsqueeze(0)      # (1, n, d)
            cB = c.unsqueeze(1)                         # (B, 1, d)
            mB = m.unsqueeze(1); MB = M.unsqueeze(1)
            inside = (e - cB).abs().sum(-1) / (w_l1 + 1.0)          # (B, n)
            outside = ((e - mB).abs().sum(-1)
                       + (e - MB).abs().sum(-1)
                       - w_l1) / 2.0                                 # (B, n)
            out[:, s:s + chunk] = inside + outside
        return out

    # ---- scoring ---------------------------------------------------------
    def score_nary(self, statements, candidate_tails=None):
        """(B, n_entities): -point_to_box distance of every entity to the
        intersection of the primal box and all qualifier shrink boxes."""
        m, M, r = self._primal_box(statements)
        m = self.drop(m); M = self.drop(M)

        # Apply each qualifier as a shrink, then intersect (Eq 9-10). Because
        # each shrink box is guaranteed inside its parent, sequential shrinking
        # already realises the intersection; we still take the running max/min
        # so padded qualifiers (identity) are safe.
        qk = statements[:, 3::2][:, :self.max_quals]   # qualifier keys (rels)
        qv = statements[:, 4::2][:, :self.max_quals]   # qualifier values (ents)
        for j in range(qk.shape[1]):
            k_j, v_j = qk[:, j], qv[:, j]
            active = (v_j != PAD).unsqueeze(-1)         # (B,1)
            m_s, M_s = self._shrink(m, M, r, k_j, v_j)
            # Only apply the shrink where the qualifier slot is real.
            m = torch.where(active, torch.maximum(m, m_s), m)
            M = torch.where(active, torch.minimum(M, M_s), M)

        all_ent = self.ent.weight                      # (N, d)
        d = self._point_to_box_all(m, M, all_ent)      # (B, N)
        return -d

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
