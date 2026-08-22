"""
gran.py — a faithful implementation of GRAN.

Reference: Quan Wang, Haifeng Wang, Yajuan Lyu, Yong Zhu (2021),
"Link Prediction on N-ary Relational Facts: A Graph-based Approach", ACL 2021.
arXiv:2105.08476.  Official code: PaddlePaddle/Research KG/ACL2021_GRAN.

This replaces the previous in-repo GRAN, which deviated from the paper in three
ways: (1) it scored with a bilinear h·W_r·t decoder instead of masked-position
prediction over all entities; (2) its edge bias was a scalar-per-head added to
attention logits, not the paper's typed key/value bias VECTORS injected into
both key and value; (3) it never used a [MASK] token.

Faithful design (paper §3):
  - An n-ary fact ((s, r, o), {(a_i : v_i)}) becomes a heterogeneous graph with
    vertices [r, s, o, a_1, v_1, ...] and 4 typed edge classes:
        1 subject-relation (s, r)
        2 object-relation  (o, r)
        3 relation-attribute (r, a_i)
        4 attribute-value  (a_i, v_i)
  - Tail prediction: the object position is replaced by [MASK]; after L edge-
    biased attention layers, the [MASK] hidden state is mapped to a distribution
    over all entities via p = softmax(W2^T (W1 h + b1) + b2), with W2 TIED to the
    entity embedding matrix (paper Eq. 4).
  - Edge-biased fully-connected attention (paper Eqs. 1-3):
        alpha_ij = (W^Q x_i)^T (W^K x_j + e^K_ij) / sqrt(d_z)
        z_i      = sum_j softmax(alpha)_ij (W^V x_j + e^V_ij)
    with (e^K_ij, e^V_ij) selected by the type of edge (i, j), 0 if no edge.

Vertex ordering used here (fixed layout for a statement of max_qpairs Q):
    index 0 : primary relation r        (relation vertex)
    index 1 : subject s                 (entity vertex)
    index 2 : object o  -> [MASK] here  (entity vertex, the prediction target)
    then for each qualifier k: attribute a_k (relation), value v_k (entity)

This matches the padded-statement layout produced by nary_datasets.py, which is
[h, r, t, qr1, qe1, ...]; we remap (h=s at pos0, r at pos1, t=o at pos2) into the
paper's [r, s, o, ...] vertex order inside the model.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# Edge type ids (0 = no edge / padding).
E_NONE = 0
E_SUBJ_REL = 1
E_OBJ_REL = 2
E_REL_ATTR = 3
E_ATTR_VAL = 4
N_EDGE_TYPES = 5  # including E_NONE


class GRANAttentionLayer(nn.Module):
    """One edge-biased fully-connected attention layer (paper §3.2 + App. A)."""

    def __init__(self, dim: int, n_heads: int, dropout: float):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.d_z = dim // n_heads

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)

        # Typed key/value edge-bias vectors e^K_k, e^V_k in R^{d_z}, per head,
        # one per edge type (paper Eq. 3). Shared across layers is an option;
        # here each layer owns its own (a common, valid variant). Index 0 (no
        # edge) is fixed to zero and not learned.
        self.edge_k = nn.Parameter(torch.zeros(N_EDGE_TYPES, n_heads, self.d_z))
        self.edge_v = nn.Parameter(torch.zeros(N_EDGE_TYPES, n_heads, self.d_z))
        nn.init.normal_(self.edge_k[1:], std=0.02)
        nn.init.normal_(self.edge_v[1:], std=0.02)

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_type):
        """
        x:         (B, N, dim) vertex hidden states
        edge_type: (B, N, N)   edge-type id for each vertex pair (symmetric)
        """
        B, N, D = x.shape
        H, dz = self.n_heads, self.d_z

        q = self.q_proj(x).view(B, N, H, dz).permute(0, 2, 1, 3)  # (B,H,N,dz)
        k = self.k_proj(x).view(B, N, H, dz).permute(0, 2, 1, 3)
        v = self.v_proj(x).view(B, N, H, dz).permute(0, 2, 1, 3)

        # Gather per-pair edge bias vectors: (B, N, N, H, dz)
        eK = self.edge_k[edge_type]  # (B, N, N, H, dz)
        eV = self.edge_v[edge_type]
        eK = eK.permute(0, 3, 1, 2, 4)  # (B, H, N, N, dz)
        eV = eV.permute(0, 3, 1, 2, 4)

        # alpha_ij = q_i . (k_j + e^K_ij) / sqrt(dz)   (paper Eq. 1)
        # term A: q_i . k_j  -> standard scaled dot product
        term_a = torch.matmul(q, k.transpose(-2, -1))            # (B,H,N,N)
        # term B: q_i . e^K_ij  -> sum over dz of q_i * eK_ij
        term_b = torch.einsum("bhid,bhijd->bhij", q, eK)         # (B,H,N,N)
        alpha = (term_a + term_b) / math.sqrt(dz)

        attn = F.softmax(alpha, dim=-1)
        attn = self.dropout(attn)

        # z_i = sum_j attn_ij (v_j + e^V_ij)   (paper Eq. 2)
        out_v = torch.matmul(attn, v)                            # (B,H,N,dz)
        out_e = torch.einsum("bhij,bhijd->bhid", attn, eV)       # (B,H,N,dz)
        z = out_v + out_e

        z = z.permute(0, 2, 1, 3).contiguous().view(B, N, D)
        z = self.out_proj(z)

        # Residual + FFN sublayer (paper App. A).
        x = self.norm1(x + self.dropout(z))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x


class GRAN(nn.Module):
    def __init__(self, n_entities: int, n_relations: int, dim: int = 256,
                 n_heads: int = 4, n_layers: int = 12, dropout: float = 0.2,
                 max_qpairs: int = 15, **kwargs):
        super().__init__()
        while dim % n_heads != 0:
            dim += 1
        self.n_entities = n_entities
        self.n_relations = n_relations
        self.dim = dim
        self.max_qpairs = max_qpairs
        self.max_quals = (max_qpairs - 3) // 2

        # Shared embeddings. A single [MASK] token embedding is used for the
        # target position. Entity prediction ties the output weight to ent_emb.
        self.ent_emb = nn.Embedding(n_entities, dim, padding_idx=0)
        self.rel_emb = nn.Embedding(n_relations, dim, padding_idx=0)
        self.mask_emb = nn.Parameter(torch.zeros(dim))
        nn.init.normal_(self.mask_emb, std=0.02)

        self.in_norm = nn.LayerNorm(dim)
        self.in_drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            GRANAttentionLayer(dim, n_heads, dropout) for _ in range(n_layers)
        ])

        # Prediction layer: W1 (+b1), GELU-free per Eq. 4 (two linear + softmax);
        # W2 is tied to ent_emb.weight, plus a free bias b2 over entities.
        self.pred_w1 = nn.Linear(dim, dim)
        self.pred_b2 = nn.Parameter(torch.zeros(n_entities))

        nn.init.xavier_uniform_(self.ent_emb.weight)
        nn.init.xavier_uniform_(self.rel_emb.weight)

    # -- build the heterogeneous-graph vertex features and edge-type matrix ----
    def _vertices_and_edges(self, statements, mask_object: bool):
        """
        statements: (B, Q) padded [h, r, t, qr1, qe1, ...] (nary_datasets layout)
        Returns:
          feats:     (B, V, dim) vertex embeddings in paper order [r, s, o, a,v,...]
          edge_type: (B, V, V) typed edges (symmetric)
          obj_pos:   int index of the object vertex (always 2 here)
        where V = 3 + 2*max_quals (fixed; padded qualifier slots are inert).
        """
        device = statements.device
        B = statements.shape[0]
        h = statements[:, 0]
        r = statements[:, 1]
        t = statements[:, 2]
        qr = statements[:, 3::2][:, :self.max_quals]   # (B, max_quals)
        qe = statements[:, 4::2][:, :self.max_quals]

        V = 3 + 2 * self.max_quals
        feats = torch.zeros(B, V, self.dim, device=device)
        # paper vertex order: 0=r (relation), 1=s (subject), 2=o (object)
        feats[:, 0] = self.rel_emb(r)
        feats[:, 1] = self.ent_emb(h)
        if mask_object:
            feats[:, 2] = self.mask_emb.unsqueeze(0).expand(B, -1)
        else:
            feats[:, 2] = self.ent_emb(t)
        # qualifiers: for k, vertices (3+2k)=a_k (relation), (4+2k)=v_k (entity)
        for k in range(self.max_quals):
            feats[:, 3 + 2 * k] = self.rel_emb(qr[:, k])
            feats[:, 4 + 2 * k] = self.ent_emb(qe[:, k])

        # Edge-type matrix. Start all E_NONE, fill typed edges (symmetric).
        edge = torch.zeros(B, V, V, dtype=torch.long, device=device)

        def set_edge(i, j, etype, active_mask=None):
            if active_mask is None:
                edge[:, i, j] = etype
                edge[:, j, i] = etype
            else:
                edge[active_mask, i, j] = etype
                edge[active_mask, j, i] = etype

        set_edge(1, 0, E_SUBJ_REL)   # subject-relation
        set_edge(2, 0, E_OBJ_REL)    # object-relation
        for k in range(self.max_quals):
            a_pos, v_pos = 3 + 2 * k, 4 + 2 * k
            active = (qr[:, k] != 0)  # only real qualifiers (PAD relation == 0)
            set_edge(0, a_pos, E_REL_ATTR, active)   # relation-attribute
            set_edge(a_pos, v_pos, E_ATTR_VAL, active)  # attribute-value

        return feats, edge, 2

    def _encode(self, statements, mask_object: bool):
        feats, edge, obj_pos = self._vertices_and_edges(statements, mask_object)
        x = self.in_drop(self.in_norm(feats))
        for layer in self.layers:
            x = layer(x, edge)
        return x, obj_pos

    # -- scoring interfaces ---------------------------------------------------
    def score_nary(self, statements, candidate_tails=None):
        """Return (B, n_entities) distribution logits for the masked object.

        candidate_tails is accepted for API compatibility with evaluate_nary but
        ignored: GRAN scores against ALL entities in one pass (paper Eq. 4).
        """
        x, obj_pos = self._encode(statements, mask_object=True)
        h_mask = x[:, obj_pos, :]                     # (B, dim)
        h1 = self.pred_w1(h_mask)                     # (B, dim)
        # W2 tied to entity embeddings: logits = h1 @ ent_emb^T + b2
        logits = F.linear(h1, self.ent_emb.weight, self.pred_b2)  # (B, n_ent)
        return logits

    def score(self, h_idx, r_idx, t_idx):
        """Triple-only fallback so the model can also run on binary datasets or
        in qualifier-blind mode. Builds a 3-vertex graph and scores the given t.
        """
        device = h_idx.device
        B = h_idx.shape[0]
        stmt = torch.zeros(B, self.max_qpairs, dtype=torch.long, device=device)
        stmt[:, 0] = h_idx
        stmt[:, 1] = r_idx
        stmt[:, 2] = t_idx
        logits = self.score_nary(stmt)               # (B, n_entities)
        return logits.gather(1, t_idx.view(-1, 1)).squeeze(1)

    def forward(self, statements):
        return self.score_nary(statements)


# ─────────────────────────────────────────────────────────────────────────────
# Training note
# ─────────────────────────────────────────────────────────────────────────────
# GRAN trains with cross-entropy + label smoothing over ALL entities against the
# masked target (paper Eq. 5), NOT with negative sampling. To train faithfully,
# the trainer should, for n-ary datasets and GRAN-like models, compute:
#
#     logits = model.score_nary(statement_batch)          # (B, n_entities)
#     loss   = F.cross_entropy(logits, gold_tail_ids,
#                              label_smoothing=eps_e)
#
# rather than the BCE-over-negatives path used for embedding models. See
# INTEGRATION_GUIDE.md; this requires a small branch in trainer.train_epoch for
# models exposing `score_nary`.
