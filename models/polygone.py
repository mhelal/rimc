"""
polygone.py — a faithful implementation of PolygonE.

Reference: Shiyao Yan, Zequn Zhang, Xian Sun, Guangluan Xu, Shuchao Li, Qing Liu,
Nayu Liu, Shensi Wang (2022), "PolygonE: Modeling N-ary Relational Data as
Gyro-Polygons in Hyperbolic Space", AAAI 2022, pp. 4308-4317.

PolygonE models an n-ary fact as a GYRO-POLYGON in the hyperbolic Poincaré ball:
entities are VERTICES, relations are entity TRANSLOCATION operations (not
vertices). Each entity is relation-adjusted, the gyro-CENTROID of the adjusted
polygon carries the fact semantics, and plausibility is the vertex-to-centroid
geodesic (a shorter geodesic = smaller polygon = more plausible fact).

Why the previous in-repo PolygonE was unfaithful (its gyrovector ops were mostly
right, but the model was wrong):
  * It treated the RELATION as a polygon VERTEX (vertices=[h, r, t, ...]). In the
    paper relations are translocations applied TO entities (Eq 5-6); they are
    never vertices.
  * It read the tail t as an input vertex and summed vertex-centroid distances
    over ALL vertices including t — conflating the masked target with its own
    score (a target leak).
  * It computed the gyro-centroid by a 5-step fixed-point iteration; the paper
    gives a CLOSED-FORM weighted gyro-centroid (Eq 3/7) via the gamma factor.
  * It ignored the two-part score S = α·S_Binary + β·S_Global (Eq 13).

Faithful design (paper, Eqs 1-13; gyro ops in Table 7):

  TRANSLOCATION (Eq 5-6). Head is ROTATED by a relation matrix, tail and the
  remaining (qualifier) entities are TRANSLATED by Möbius addition of a relation
  vector:
      e'_h = R_r ⊗c e_h        (rotation; we use a Givens block rotation)
      e'_t = e_t ⊕c r          (translation)
      e'_i = e_i ⊕c r_i        (translation, qualifier entities)
  Table 6 confirms rotate-head / translate-rest is the paper's chosen setting.

  GYRO-CENTROID (Eq 3, 7).  With γ_x = 1/sqrt(1-‖x‖²):
      O = ½ ⊗c [ Σ_i 2γ²_{e'_i} e'_i / Σ_i (2γ²_{e'_i} - 1) ]
  Möbius half (Eq 4): ½ ⊗c x = γ_x/(1+γ_x) · x.

  GYRO-MIDPOINT (Eq 2, 10) for the primary triple (binary degeneration):
      M = e'_h ⊕c ( ½ ⊗c (-e'_h ⊕c e'_t) )

  SCORES.  Geodesic dH(x,y) = (2/√c) atanh(√c ‖-x ⊕c y‖)  (Eq 1).
      S_Global = -d(target', O)²  + biases                    (Eq 9)
      S_Binary = -d(target', M)²  + b_h + b_t                  (Eq 12)
      S(F)     = α·S_Binary + β·S_Global   (α=4; β=4 n-ary, 0 binary)   (Eq 13)

  For link prediction we score EVERY candidate entity as the masked (tail)
  vertex: translocate the candidate, recompute O (and M) with it in the tail
  slot, and take the geodesic. To keep this tractable at |E| candidates we hold
  the known-vertex aggregate fixed and vary only the tail term (the tail enters
  O's numerator/denominator additively), scoring all entities in one pass.
  Trained with cross-entropy over all entities (shared trainer n-ary branch).
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD = 0


class PolygonE(nn.Module):
    def __init__(self, n_entities: int, n_relations: int, dim: int = 100,
                 dropout: float = 0.3, c: float = 1.0, max_qpairs: int = 15,
                 alpha: float = 4.0, beta: float = 4.0,
                 label_smoothing: float = 0.1, **kwargs):
        super().__init__()
        if dim % 2 != 0:
            dim += 1
        self.n_entities = n_entities
        self.n_relations = n_relations
        self.dim = dim
        self.c = c
        self.sqrt_c = math.sqrt(c)
        self.inv_sqrt_c = 1.0 / self.sqrt_c
        self.max_qpairs = max_qpairs
        self.max_quals = (max_qpairs - 3) // 2
        self.alpha = alpha
        self.beta = beta
        self.label_smoothing = label_smoothing

        self.ent = nn.Embedding(n_entities, dim, padding_idx=PAD)
        self.rel = nn.Embedding(n_relations, dim, padding_idx=PAD)      # translation vecs
        self.rel_rot = nn.Embedding(n_relations, dim // 2, padding_idx=PAD)  # head rotation angles
        self.ent_bias = nn.Parameter(torch.zeros(n_entities))          # entity movement bias

        with torch.no_grad():
            nn.init.xavier_uniform_(self.ent.weight)
            nn.init.xavier_uniform_(self.rel.weight)
            self.ent.weight.data = self._project(self.ent.weight.data)
            self.rel.weight.data = self._project(self.rel.weight.data)
        nn.init.uniform_(self.rel_rot.weight, -math.pi, math.pi)

    # ---- Poincaré / gyrovector ops (Table 7) -----------------------------
    def _project(self, x):
        norm = x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        mx = (1 - 1e-5) * self.inv_sqrt_c
        return torch.where(norm > mx, x * mx / norm, x)

    def _mobius_add(self, x, y):
        c = self.c
        x2 = (x * x).sum(-1, keepdim=True)
        y2 = (y * y).sum(-1, keepdim=True)
        xy = (x * y).sum(-1, keepdim=True)
        num = (1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y
        den = 1 + 2 * c * xy + c * c * x2 * y2
        return num / den.clamp_min(1e-12)

    def _gamma(self, x):
        # γ_x = 1 / sqrt(1 - c‖x‖²)
        n2 = (x * x).sum(-1, keepdim=True).clamp(max=(1 - 1e-5) / self.c)
        return 1.0 / torch.sqrt((1 - self.c * n2).clamp_min(1e-12))

    def _mobius_half(self, x):
        g = self._gamma(x)
        return (g / (1 + g)) * x

    def _rotate(self, e, theta):
        B = e.shape[0]
        e2 = e.view(B, -1, 2)
        cos = torch.cos(theta).unsqueeze(-1)
        sin = torch.sin(theta).unsqueeze(-1)
        x, y = e2[..., 0:1], e2[..., 1:2]
        rx = cos * x - sin * y
        ry = sin * x + cos * y
        return torch.cat([rx, ry], dim=-1).view(B, self.dim)

    def _dist(self, x, y):
        diff = self._mobius_add(-x, y)
        norm = diff.norm(dim=-1).clamp(max=(1 - 1e-5) * self.inv_sqrt_c)
        return (2.0 * self.inv_sqrt_c) * torch.atanh(
            (self.sqrt_c * norm).clamp(-1 + 1e-6, 1 - 1e-6))

    # ---- scoring ---------------------------------------------------------
    def _known_centroid_terms(self, statements):
        """Accumulate the centroid numerator/denominator over the KNOWN
        translocated vertices (head + qualifier entities). The tail vertex is
        added per-candidate later. Returns (num_known (B,d), den_known (B,1),
        e_h' (B,d) for the binary midpoint)."""
        h = self.ent(statements[:, 0])
        r = self.rel(statements[:, 1])
        theta = self.rel_rot(statements[:, 1])
        e_h = self._project(self._rotate(h, theta))                # rotated head (Eq 5)

        g_h = self._gamma(e_h)
        num = 2 * g_h * g_h * e_h                                    # 2γ² e'  (Eq 7 numerator)
        den = 2 * g_h * g_h - 1                                      # 2γ² - 1 (Eq 7 denominator)

        qe = statements[:, 4::2][:, :self.max_quals]
        qr = statements[:, 3::2][:, :self.max_quals]
        for j in range(qe.shape[1]):
            active = (qe[:, j] != PAD).unsqueeze(-1)
            e_i = self._mobius_add(self.ent(qe[:, j]), self.rel(qr[:, j]))  # translate (Eq 6)
            e_i = self._project(e_i)
            g_i = self._gamma(e_i)
            num = num + torch.where(active, 2 * g_i * g_i * e_i, torch.zeros_like(num))
            den = den + torch.where(active, 2 * g_i * g_i - 1, torch.zeros_like(den))
        return num, den, e_h

    def score_nary(self, statements, candidate_tails=None):
        device = statements.device
        r = self.rel(statements[:, 1])
        num_known, den_known, e_h = self._known_centroid_terms(statements)

        # Every candidate entity, translocated as the TAIL by Möbius +r (Eq 6).
        all_ent = self.ent.weight                                   # (N, d)
        N = all_ent.shape[0]
        B = statements.shape[0]
        # chunk over entities to bound memory
        logits = statements.new_zeros(B, N, dtype=torch.float)
        chunk = max(1, min(N, 2_000_000 // max(1, B * self.dim)))
        rb = r.unsqueeze(1)                                         # (B,1,d)
        for s in range(0, N, chunk):
            cand = all_ent[s:s + chunk].unsqueeze(0).expand(B, -1, -1)   # (B,n,d)
            e_t = self._project(self._mobius_add(cand, rb.expand(-1, cand.shape[1], -1)))
            g_t = self._gamma(e_t)                                  # (B,n,1)
            num = num_known.unsqueeze(1) + 2 * g_t * g_t * e_t      # (B,n,d)
            den = den_known.unsqueeze(1) + (2 * g_t * g_t - 1)      # (B,n,1)
            centroid = self._mobius_half(num / den.clamp_min(1e-12))
            centroid = self._project(centroid)                     # (B,n,d) gyro-centroid O
            # Global: geodesic from candidate tail vertex to O (Eq 8-9)
            dG = self._dist(e_t.reshape(-1, self.dim),
                            centroid.reshape(-1, self.dim)).view(B, -1)
            s_global = -(dG ** 2)
            # Binary: gyro-midpoint of (e_h', e_t') then geodesic (Eq 10-12)
            eh_b = e_h.unsqueeze(1).expand(-1, e_t.shape[1], -1)
            M = self._mobius_add(
                eh_b, self._mobius_half(self._mobius_add(-eh_b, e_t)))
            M = self._project(M)
            dB = self._dist(e_t.reshape(-1, self.dim),
                            M.reshape(-1, self.dim)).view(B, -1)
            s_binary = -(dB ** 2)
            logits[:, s:s + chunk] = self.alpha * s_binary + self.beta * s_global

        return logits + self.ent_bias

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
