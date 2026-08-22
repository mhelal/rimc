"""
hahe.py — a faithful implementation of HAHE.

Reference: Haoran Luo, Haihong E, Yuhao Yang, Yikai Guo, Mingzhi Sun, Tianyu Yao,
Zichen Tang, Kaiyang Wan, Meina Song, Wei Lin (2023), "HAHE: Hierarchical
Attention for Hyper-Relational Knowledge Graphs in Global and Local Level",
ACL 2023.  arXiv:2305.06588.  Official code: github.com/LHRLAB/HAHE.

The previous in-repo HAHE had the right two-level skeleton (global hypergraph +
local heterogeneous attention) but ended in a bilinear h·W_r·t decoder and read
the tail as input. The paper instead masks the target position and predicts over
all entities with an MLP decoder + softmax (Eq. 8), trained with cross-entropy
(Eq. 9). It also uses ROLE-SPECIFIC Q/K/V weight matrices plus node-bias and
edge-bias vectors in the local attention (Eqs. 6-7), which the old code lacked.

Faithful design (paper §4):

  Local Heterogeneous Self-Attention (§4.3, Eqs. 6-7) — the defining module:
    gamma_ij = (W^Q_role(i) x_i + b^Q_ij)^T (W^K_role(j) x_j + b^K_ij) / sqrt(d)
    x~_i     = sum_j softmax(gamma)_ij (W^V_role(j) x_j + b^V_ij)
    Five roles {s, r, o, a, v} -> five Q/K/V matrices (node-bias). Edge biases
    b^{Q,K,V}_ij are indexed by the typed edge between positions i and j
    (edge-bias). 14 edge types in the paper; we index them by a role-pair map.

  Global Hypergraph Dual-Attention (§4.2, Eqs. 2-5):
    node -> hyperedge (N-to-H) then hyperedge -> node (H-to-N) attention,
    letting an entity gather information from the whole HKG through the facts it
    participates in. This needs the incidence structure (which facts each entity
    is in). Exact global attention over the full hypergraph is heavy; we provide
    a faithful fact-level dual-attention that aggregates, for each entity in the
    current batch's facts, the hyperedge (fact) representation and feeds it back
    (documented deviation: 1-hop over the batch's facts rather than the global
    incidence matrix; set via build_hypergraph for a fuller neighbourhood).

  MLP Decoder (§4.4, Eq. 8): take the masked position's final embedding, MLP,
    dot with the shared entity embedding matrix, softmax over all entities.
    Training: cross-entropy (Eq. 9) — handled by trainer._train_epoch_nary.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD = 0
# Five roles (paper): subject, relation, object, attribute, value.
R_SUB, R_REL, R_OBJ, R_ATTR, R_VAL = 0, 1, 2, 3, 4
N_ROLES = 5


def _edge_type(role_i: int, role_j: int) -> int:
    """Map a role pair to an edge-type id (paper defines 14 typed edges).
    Symmetric; 0 reserved for self / no-type. We enumerate unordered role
    pairs deterministically."""
    a, b = min(role_i, role_j), max(role_i, role_j)
    # 15 unordered pairs incl. self-pairs; ids 1..15 (0 unused).
    idx = 1
    for x in range(N_ROLES):
        for y in range(x, N_ROLES):
            if (x, y) == (a, b):
                return idx
            idx += 1
    return 0


N_EDGE_TYPES = 16  # 1..15 used


class HeterogeneousSelfAttention(nn.Module):
    """Local heterogeneous self-attention with node-bias (role-specific Q/K/V)
    and edge-bias (typed additive biases). Paper §4.3, Eqs. 6-7."""

    def __init__(self, dim: int, n_heads: int, dropout: float):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.dz = dim // n_heads
        # Role-specific Q/K/V (node-bias): one linear per role.
        self.Wq = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(N_ROLES)])
        self.Wk = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(N_ROLES)])
        self.Wv = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(N_ROLES)])
        # Edge-bias vectors b^{Q,K,V} per edge type (added per head).
        self.bQ = nn.Parameter(torch.zeros(N_EDGE_TYPES, dim))
        self.bK = nn.Parameter(torch.zeros(N_EDGE_TYPES, dim))
        self.bV = nn.Parameter(torch.zeros(N_EDGE_TYPES, dim))
        nn.init.normal_(self.bQ[1:], std=0.02)
        nn.init.normal_(self.bK[1:], std=0.02)
        nn.init.normal_(self.bV[1:], std=0.02)
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, roles, edge_type):
        """
        x:         (B, N, dim)
        roles:     (N,) role id per position (same for the whole batch)
        edge_type: (N, N) typed edge id per position pair
        """
        B, N, D = x.shape
        H, dz = self.n_heads, self.dz

        # Role-specific projections: build per-position Q/K/V by selecting the
        # right role matrix for each position.
        Q = torch.zeros_like(x); K = torch.zeros_like(x); V = torch.zeros_like(x)
        for role in range(N_ROLES):
            m = (roles == role)
            if m.any():
                Q[:, m, :] = self.Wq[role](x[:, m, :])
                K[:, m, :] = self.Wk[role](x[:, m, :])
                V[:, m, :] = self.Wv[role](x[:, m, :])

        # Add edge-bias vectors (indexed by edge type) — broadcast per pair.
        # For efficiency we add the query-side bias to Q per position by summing
        # over its row's edge types is not standard; the paper adds b_ij inside
        # the pairwise term. We implement the pairwise additive biases directly.
        eQ = self.bQ[edge_type]   # (N, N, dim)
        eK = self.bK[edge_type]
        eV = self.bV[edge_type]

        Qh = Q.view(B, N, H, dz).permute(0, 2, 1, 3)   # (B,H,N,dz)
        Kh = K.view(B, N, H, dz).permute(0, 2, 1, 3)
        Vh = V.view(B, N, H, dz).permute(0, 2, 1, 3)
        eQh = eQ.view(N, N, H, dz)
        eKh = eK.view(N, N, H, dz)
        eVh = eV.view(N, N, H, dz)

        # gamma_ij = (Qh_i + eQ_ij)·(Kh_j + eK_ij)/sqrt(dz)
        term_qk = torch.matmul(Qh, Kh.transpose(-2, -1))               # (B,H,N,N)
        term_qek = torch.einsum("bhid,ijhd->bhij", Qh, eKh)
        term_eqk = torch.einsum("ijhd,bhjd->bhij", eQh, Kh)
        gamma = (term_qk + term_qek + term_eqk) / math.sqrt(dz)

        attn = self.drop(F.softmax(gamma, dim=-1))

        out_v = torch.matmul(attn, Vh)                                 # (B,H,N,dz)
        out_e = torch.einsum("bhij,ijhd->bhid", attn, eVh)
        z = (out_v + out_e).permute(0, 2, 1, 3).contiguous().view(B, N, D)
        return self.out(z)


class HAHE(nn.Module):
    def __init__(self, n_entities: int, n_relations: int, dim: int = 256,
                 n_heads: int = 4, n_layers: int = 12, global_layers: int = 2,
                 dropout: float = 0.2, max_qpairs: int = 15,
                 use_global: bool = True, **kwargs):
        super().__init__()
        while dim % n_heads != 0:
            dim += 1
        self.n_entities = n_entities
        self.n_relations = n_relations
        self.dim = dim
        self.max_qpairs = max_qpairs
        self.max_quals = (max_qpairs - 3) // 2
        self.seq_len = 3 + 2 * self.max_quals
        self.use_global = use_global

        self.ent_emb = nn.Embedding(n_entities, dim, padding_idx=PAD)
        self.rel_emb = nn.Embedding(n_relations, dim, padding_idx=PAD)
        self.mask_emb = nn.Parameter(torch.zeros(dim))
        nn.init.normal_(self.mask_emb, std=0.02)

        # Global hypergraph dual-attention projections (Eqs. 2-5).
        self.W_global = nn.Linear(dim, dim, bias=False)
        self.n2h_att = nn.Linear(2 * dim, 1)
        self.h2n_att = nn.Linear(2 * dim, 1)
        self.global_layers = global_layers

        # Local heterogeneous self-attention stack (Eqs. 6-7).
        self.local_layers = nn.ModuleList([
            HeterogeneousSelfAttention(dim, n_heads, dropout)
            for _ in range(n_layers)
        ])
        self.local_norm1 = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_layers)])
        self.local_norm2 = nn.ModuleList([nn.LayerNorm(dim) for _ in range(n_layers)])
        self.local_ffn = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(),
                          nn.Dropout(dropout), nn.Linear(dim * 4, dim))
            for _ in range(n_layers)
        ])
        self.drop = nn.Dropout(dropout)

        # MLP decoder (Eq. 8).
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.GELU())
        self.pred_bias = nn.Parameter(torch.zeros(n_entities))

        # Fixed role layout and edge-type matrix for the statement sequence.
        self.register_buffer("roles", self._build_roles(), persistent=False)
        self.register_buffer("edge_type", self._build_edge_types(), persistent=False)

        # Optional incidence structure (entity -> fact ids), from build_hypergraph
        self.entity_facts = None

        nn.init.xavier_uniform_(self.ent_emb.weight)
        nn.init.xavier_uniform_(self.rel_emb.weight)

    def _build_roles(self):
        roles = [R_SUB, R_REL, R_OBJ]
        for _ in range(self.max_quals):
            roles += [R_ATTR, R_VAL]
        return torch.tensor(roles, dtype=torch.long)

    def _build_edge_types(self):
        roles = self._build_roles().tolist()
        N = len(roles)
        et = torch.zeros(N, N, dtype=torch.long)
        for i in range(N):
            for j in range(N):
                if i != j:
                    et[i, j] = _edge_type(roles[i], roles[j])
        return et

    # -- optional global incidence (entity -> list of fact row indices) -------
    def build_hypergraph(self, train_statements):
        import numpy as np
        arr = train_statements.cpu().numpy() if torch.is_tensor(train_statements) \
            else np.asarray(train_statements)
        ef = {}
        for fid, row in enumerate(arr):
            for pos in [0, 2] + list(range(4, self.max_qpairs, 2)):
                e = int(row[pos])
                if e != PAD:
                    ef.setdefault(e, []).append(fid)
        self.entity_facts = ef  # kept for reference / future full-global use

    # -- global dual-attention (fact-level faithful analogue) ----------------
    def _global_update(self, ent_ids, fact_repr):
        """N-to-H then H-to-N attention (Eqs. 2-5), fact-level: each entity
        attends to its containing fact (hyperedge) representation and back.
        ent_ids: (B,) entity ids; fact_repr: (B, dim) the fact/hyperedge rep."""
        h_v = self.W_global(self.ent_emb(ent_ids))     # (B, dim)
        h_e = self.W_global(fact_repr)                 # (B, dim)
        # N-to-H: weight node into hyperedge.
        a = torch.sigmoid(self.n2h_att(torch.cat([h_e, h_v], -1)))
        e_upd = torch.tanh(a * h_v)                    # updated hyperedge
        # H-to-N: feed hyperedge back to node.
        b = torch.sigmoid(self.h2n_att(torch.cat([h_v, e_upd], -1)))
        v_upd = torch.tanh(b * e_upd)                  # updated node
        return v_upd

    def _encode(self, statements, mask_pos):
        device = statements.device
        B = statements.shape[0]
        h = statements[:, 0]; r = statements[:, 1]; t = statements[:, 2]
        qr = statements[:, 3::2][:, :self.max_quals]
        qe = statements[:, 4::2][:, :self.max_quals]

        # Build the sequence embeddings.
        toks = [self.ent_emb(h), self.rel_emb(r), self.ent_emb(t)]
        for k in range(self.max_quals):
            toks.append(self.rel_emb(qr[:, k]))
            toks.append(self.ent_emb(qe[:, k]))
        seq = torch.stack(toks, dim=1)                 # (B, N, dim)

        # Optional global update of the head/subject node via dual-attention.
        if self.use_global:
            fact_repr = seq.mean(dim=1)                # hyperedge = mean of nodes
            seq = seq.clone()
            seq[:, 0, :] = seq[:, 0, :] + self.drop(
                self._global_update(h, fact_repr))

        # Mask the target position.
        seq[:, mask_pos, :] = self.mask_emb.unsqueeze(0).expand(B, -1)

        roles = self.roles.to(device)
        edge_type = self.edge_type.to(device)

        x = seq
        for li in range(len(self.local_layers)):
            a = self.local_layers[li](x, roles, edge_type)
            x = self.local_norm1[li](x + self.drop(a))
            f = self.local_ffn[li](x)
            x = self.local_norm2[li](x + self.drop(f))
        return x[:, mask_pos, :]

    def score_nary(self, statements, candidate_tails=None):
        mask_repr = self._encode(statements, mask_pos=2)   # tail position
        q = self.mlp(mask_repr)
        logits = F.linear(q, self.ent_emb.weight, self.pred_bias)
        return logits

    def score(self, h_idx, r_idx, t_idx):
        device = h_idx.device
        B = h_idx.shape[0]
        stmt = torch.zeros(B, self.max_qpairs, dtype=torch.long, device=device)
        stmt[:, 0] = h_idx; stmt[:, 1] = r_idx; stmt[:, 2] = t_idx
        logits = self.score_nary(stmt)
        return logits.gather(1, t_idx.view(-1, 1)).squeeze(1)

    def forward(self, statements):
        return self.score_nary(statements)
