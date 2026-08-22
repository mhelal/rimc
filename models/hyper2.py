"""
hyper2.py — a faithful implementation of HYPER2.

Reference: Shiyao Yan, Zequn Zhang, Xian Sun, Guangluan Xu, Li Jin, Shuchao Li
(2022), "HYPER2: Hyperbolic Poincaré Embedding for Hyper-Relational Link
Prediction", Neurocomputing 492:440-451.  arXiv:2104.09871.

Faithful mechanism (paper §3-4):

  - A fact is (r, e_1, e_2, ..., e_n). e_1, e_2 are PRIMARY entities (head/tail);
    e_i for i in (2, n] are AFFILIATED entities. Head/tail prediction fills a
    masked PRIMARY slot; the model ranks all candidate entities for it.

  - All entities live on the Poincaré ball. HYPER2's aggregation (Fig. 4):
    entities are projected to the TANGENT SPACE (at the origin) where two
    operations capture the interaction of primary and affiliated entities:
      (i)  ADDITION           — combine primary (head) with relation, and
      (ii) ELEMENT-WISE MIN   — fold affiliated entities into the primary
                                representation (min over the affiliated set,
                                the paper's explicit "element-wise minimization").
    The resulting primary representation is projected BACK to hyperbolic space,
    and scoring is by hyperbolic (Poincaré) distance to the candidate entity.



  This version fixes the scoring semantics: the masked primary entity is NEVER
  fed in; the query representation is built from the known primary entity + r
  (tangent-space addition) and the affiliated entities (element-wise min), then
  every candidate entity is scored by hyperbolic distance. Trained with
  cross-entropy over all entities (the shared trainer n-ary branch).
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD = 0


class HYPER2(nn.Module):
    def __init__(self, n_entities: int, n_relations: int, dim: int = 100,
                 dropout: float = 0.3, c: float = 1.0, max_qpairs: int = 15,
                 label_smoothing: float = 0.1, **kwargs):
        super().__init__()
        self.n_entities = n_entities
        self.n_relations = n_relations
        self.dim = dim
        self.c = c
        self.sqrt_c = math.sqrt(c)
        self.inv_sqrt_c = 1.0 / self.sqrt_c
        self.max_qpairs = max_qpairs
        self.max_quals = (max_qpairs - 3) // 2
        self.label_smoothing = label_smoothing

        self.ent_emb = nn.Embedding(n_entities, dim, padding_idx=PAD)
        self.rel_emb = nn.Embedding(n_relations, dim, padding_idx=PAD)
        self.drop = nn.Dropout(dropout)
        # Per-entity bias for the distance-based score (as in Poincaré KGE, MuRP).
        self.ent_bias = nn.Parameter(torch.zeros(n_entities))

        nn.init.xavier_uniform_(self.ent_emb.weight)
        nn.init.xavier_uniform_(self.rel_emb.weight)
        with torch.no_grad():
            self.ent_emb.weight.data = self._project(self.ent_emb.weight.data)
            self.rel_emb.weight.data = self._project(self.rel_emb.weight.data)

    # ---- Poincaré-ball operations (curvature c) --------------------------
    def _project(self, x):
        norm = x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        max_norm = (1 - 1e-5) * self.inv_sqrt_c
        scale = torch.where(norm > max_norm, max_norm / norm, torch.ones_like(norm))
        return x * scale

    def _mobius_add(self, x, y):
        c = self.c
        x2 = (x * x).sum(-1, keepdim=True)
        y2 = (y * y).sum(-1, keepdim=True)
        xy = (x * y).sum(-1, keepdim=True)
        num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
        den = 1 + 2 * c * xy + c * c * x2 * y2
        return num / den.clamp_min(1e-12)

    def _log0(self, y):
        """Log map at the origin: tangent vector for a point y on the ball."""
        norm = y.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return (self.inv_sqrt_c * torch.atanh((self.sqrt_c * norm).clamp(-1 + 1e-6, 1 - 1e-6))
                ) * (y / norm)

    def _exp0(self, v):
        """Exp map at the origin: point on the ball for a tangent vector v."""
        norm = v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return torch.tanh(self.sqrt_c * norm) * self.inv_sqrt_c * (v / norm)

    def _dist_all(self, query_h, all_ent):
        """Poincaré distance from each query (B,d) to every entity (N,d),
        returning (B,N), using the closed form
            d(x,y) = (2/sqrt c) atanh( sqrt c * || -x (+)_c y || )
        with a broadcasting Möbius-add that avoids materialising (B,N,d) where
        possible. We compute the Möbius-add norm squared in closed form:
            || -x (+) y ||^2 = ( a*||x||^2 - 2 b + ||y||^2 ) / den^2-form.
        To stay numerically identical to _mobius_add we expand once in (B,N,d);
        entity count on standard KGs (~14.5k) times batch fits comfortably, but
        we chunk over entities to cap peak memory."""
        c = self.c
        B, d = query_h.shape
        N = all_ent.shape[0]
        out = query_h.new_empty(B, N)
        x2 = (query_h * query_h).sum(-1, keepdim=True)          # (B,1)
        chunk = max(1, min(N, 4_000_000 // max(1, B * d)))
        for s in range(0, N, chunk):
            y = all_ent[s:s + chunk]                            # (n,d)
            y2 = (y * y).sum(-1)                                 # (n,)
            # -x (+)_c y  with x=query (B,d), y=(n,d) -> (B,n,d)
            xb = query_h.unsqueeze(1)                           # (B,1,d)
            yb = y.unsqueeze(0)                                 # (1,n,d)
            xy = (xb * yb).sum(-1)                               # (B,n)
            num = (1 - 2 * c * xy + c * y2.unsqueeze(0)) * (-xb) \
                + (1 - c * x2) * yb                              # (B,n,d)
            den = (1 - 2 * c * xy + c * c * x2 * y2.unsqueeze(0)).unsqueeze(-1)
            mob = num / den.clamp_min(1e-12)                    # (B,n,d)
            norm = mob.norm(dim=-1).clamp(max=(1 - 1e-5) * self.inv_sqrt_c)
            out[:, s:s + chunk] = (2.0 * self.inv_sqrt_c) * torch.atanh(
                (self.sqrt_c * norm).clamp(-1 + 1e-6, 1 - 1e-6))
        return out

    # ---- scoring ---------------------------------------------------------
    def score_nary(self, statements, candidate_tails=None):
        """(B, n_entities): score every entity for the masked primary (tail)."""
        device = statements.device
        h = self.ent_emb(statements[:, 0])          # known primary entity (head)
        r = self.rel_emb(statements[:, 1])
        qe = statements[:, 4::2][:, :self.max_quals]  # affiliated entity ids

        # Project known factors to the tangent space at the origin.
        h_t = self._log0(self._project(h))
        r_t = self._log0(self._project(r))

        # (i) tangent-space ADDITION of primary entity and relation.
        query_t = self.drop(h_t + r_t)

        # (ii) ELEMENT-WISE MIN over affiliated entities (paper's operation),
        #      folded into the primary representation. Masked (pad) affiliated
        #      slots are set to +inf so they never win the min.
        if qe.shape[1] > 0:
            aff = self.ent_emb(qe)                   # (B, Q, d)
            aff_t = self._log0(self._project(aff))   # (B, Q, d)
            pad_mask = (qe == PAD).unsqueeze(-1)      # (B, Q, 1)
            aff_t = aff_t.masked_fill(pad_mask, float("inf"))
            has_aff = (~(qe == PAD)).any(dim=1, keepdim=True)  # (B,1)
            aff_min = aff_t.min(dim=1).values          # (B, d)
            aff_min = torch.where(
                has_aff, aff_min, torch.zeros_like(aff_min))
            # Combine primary+relation query with affiliated min-interaction.
            query_t = torch.minimum(query_t, torch.where(
                has_aff, aff_min, query_t))

        # Project the primary query back to hyperbolic space.
        query_h = self._project(self._exp0(query_t))  # (B, d)

        # Score every candidate entity by (negative) hyperbolic distance.
        all_ent = self._project(self.ent_emb.weight)  # (N, d)
        d = self._dist_all(query_h, all_ent)          # (B, N)
        return -d + self.ent_bias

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
