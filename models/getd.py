"""
getd.py — a  implementation of GETD.

Reference: Yu Liu, Quanming Yao, Yong Li (2020), "Generalizing Tensor
Decomposition for N-ary Relational Knowledge Bases", The Web Conference (WWW)
2020, pp. 1104-1114.  arXiv:2007.03988.  Official code: github.com/liuyuaa/GETD
(built on TuckER, github.com/ibalazevic/TuckER).

The previous in-repo GETD deviated from the paper: it added non-paper
proj_h/proj_r/proj_t linear layers + per-mode LayerNorm, used per-block
INDEPENDENT 3-D factors (not the cyclic Tensor-Ring contraction), and scored a
single (h, r, t) triple rather than the paper's n-ary Tucker/TR multilinear
product with 1-N scoring. It also computed a plain scalar rather than a
distribution over all entities.

Faithful design (paper §3; see also S2S Eq. 3):

  An n-ary fact (r, e_1, ..., e_n) is scored by a Tucker-style multilinear
  product with an (n+1)-mode core tensor G:
        X ≈ G ×_1 R^T ×_2 E^T ×_3 ... ×_{n+1} E^T                    (TuckER n-ary)
  The core G grows exponentially with arity, so GETD approximates it with
  TENSOR-RING decomposition: reshape G into a c-order tensor and decompose into
  c latent 3-order tensors {W_i ∈ R^{n_i × d_i × n_{i+1}}} connected cyclically
  (n_1 = n_{c+1}, the "ring"):
        G ≈ TR(W_1, ..., W_c)                                        (Eq. 3)

  KEY PROPERTIES (both preserved here):
    * FIXED ARITY. GETD handles a single arity: every fact has the same number
      of entities. This is its defining limitation (S2S later removed it). We
      therefore treat the padded statement's REAL positions (main triple + the
      present qualifier entities) as the fixed tuple for a given dataset arity.
    * 1-N SCORING. Like TuckER, GETD scores a masked position against ALL
      entities in one pass, trained with BCE + label smoothing.

  Implementation of the TR core: we build the full multilinear map for the
  "predict the tail/target entity" query by contracting the relation vector and
  the known entity vectors through the tensor ring, producing a d_e-dim query
  vector that is dotted with the entity embedding matrix E to give logits over
  all entities. The TR cores are the only interaction parameters (no per-mode
  projections, no LayerNorm — faithful to the paper).

Arity handling: `arity` is the number of ENTITY slots in a fact (2 for a plain
triple, 3 for one-qualifier, ...). For mixed-arity n-ary datasets (WD50K etc.),
GETD's assumption is violated; we run it at the dataset's dominant/target arity
and treat extra qualifier slots by masking (documented deviation — GETD is,
strictly, only for fixed-arity data; this is why S2S exists).
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD = 0


class GETD(nn.Module):
    def __init__(self, n_entities: int, n_relations: int, dim: int = 100,
                 tr_rank: int = 20, n_cores: int = 4, dropout: float = 0.3,
                 max_qpairs: int = 15, arity: int = 2,
                 label_smoothing: float = 0.1, **kwargs):
        """
        dim:      entity/relation embedding dimension d_e = d_r = dim.
        tr_rank:  Tensor-Ring rank (n_1 = ... = n_{c+1}); paper's TR-ranks.
        n_cores:  number of latent 3-order TR cores c.
        arity:    number of entity slots per fact (2 = binary triple).
        """
        super().__init__()
        self.n_entities = n_entities
        self.n_relations = n_relations
        self.dim = dim
        self.max_qpairs = max_qpairs
        self.max_quals = (max_qpairs - 3) // 2
        self.arity = arity
        self.tr_rank = tr_rank
        self.n_cores = n_cores
        self.label_smoothing = label_smoothing

        self.ent_emb = nn.Embedding(n_entities, dim, padding_idx=PAD)
        self.rel_emb = nn.Embedding(n_relations, dim, padding_idx=PAD)

        # Tensor-Ring cores approximating the (n+1)-mode Tucker core.
        # The reshaped core has c modes of size d_i with prod(d_i) = d_r * d_e^n.
        # For a tractable,  realisation we use the common GETD setup where
        # each core carries one "mode dimension" equal to `dim`, and the cyclic
        # TR-ranks tie them: W_i in R^{tr_rank x dim x tr_rank}.
        self.cores = nn.ParameterList([
            nn.Parameter(torch.randn(tr_rank, dim, tr_rank) * (1.0 / dim))
            for _ in range(n_cores)
        ])

        self.input_drop = nn.Dropout(dropout)
        self.hidden_drop = nn.Dropout(dropout)
        self.bn = nn.BatchNorm1d(dim)
        self.pred_bias = nn.Parameter(torch.zeros(n_entities))

        nn.init.xavier_uniform_(self.ent_emb.weight)
        nn.init.xavier_uniform_(self.rel_emb.weight)

    # -- assemble the TR core into a usable multilinear operator --------------
    def _ring_chain(self):
        """Contract the cyclic TR cores into a single operator of shape
        (dim, dim, ..., dim) would be exponential; instead we keep them factored
        and contract against inputs on the fly. This returns the list of cores.
        """
        return self.cores

    def _tucker_query(self, r_vec, known_ent_vecs):
        """Produce a d_e-dim query vector for the masked entity by contracting
        the relation vector and the known entity vectors through the TR cores.

        r_vec:            (B, dim)
        known_ent_vecs:   list of (B, dim), one per known entity slot.
        Returns:          (B, dim) query for the masked slot.
        """
        B = r_vec.shape[0]
        # Start a running message that carries the ring's bond dimension.
        # msg: (B, tr_rank, tr_rank), initialised as identity per batch so the
        # cyclic product is well-defined.
        eye = torch.eye(self.tr_rank, device=r_vec.device)
        msg = eye.unsqueeze(0).expand(B, -1, -1).clone()

        inputs = [r_vec] + list(known_ent_vecs)
        # Contract each input with successive cores; cores cycle if fewer than
        # inputs (ring). Each contraction: (B,r,r) x core(r,dim,r) x input(B,dim).
        for i, vec in enumerate(inputs):
            core = self.cores[i % self.n_cores]           # (r, dim, r)
            # weight core by the input vector along the dim axis -> (B, r, r)
            wc = torch.einsum("adb,cd->cab", core, vec)   # (B, r, r)
            msg = torch.bmm(msg, wc)                       # (B, r, r)

        # Close the ring for the masked slot using the next core, leaving its
        # dim axis open to produce the query vector.
        close = self.cores[len(inputs) % self.n_cores]    # (r, dim, r)
        # query_d = sum_{a,b} msg[a,b] * close[b, d, a]  -> (B, dim)
        query = torch.einsum("cab,bda->cd", msg, close)   # (B, dim)
        return query

    # -- 1-N scoring over all entities ---------------------------------------
    def score_nary(self, statements, candidate_tails=None):
        device = statements.device
        B = statements.shape[0]
        r = self.rel_emb(statements[:, 1])
        h = self.ent_emb(statements[:, 0])
        # Known entities = head + present qualifier entities up to (arity-1).
        known = [h]
        qe = statements[:, 4::2][:, :self.max_quals]
        need = max(0, self.arity - 1 - len(known))  # extra known entity slots
        for k in range(need):
            known.append(self.ent_emb(qe[:, k]))

        r = self.input_drop(r)
        query = self._tucker_query(r, known)              # (B, dim)
        query = self.hidden_drop(self.bn(query))
        logits = F.linear(query, self.ent_emb.weight, self.pred_bias)
        return logits

    def nary_loss(self, logits, gold):
        """TuckER/GETD 1-N BCE with label smoothing."""
        B, N = logits.shape
        targets = torch.zeros(B, N, device=logits.device)
        targets[torch.arange(B), gold] = 1.0
        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + self.label_smoothing / N
        return F.binary_cross_entropy_with_logits(logits, targets)

    def score(self, h_idx, r_idx, t_idx):
        device = h_idx.device
        B = h_idx.shape[0]
        stmt = torch.zeros(B, self.max_qpairs, dtype=torch.long, device=device)
        stmt[:, 0] = h_idx; stmt[:, 1] = r_idx; stmt[:, 2] = t_idx
        logits = self.score_nary(stmt)
        return logits.gather(1, t_idx.view(-1, 1)).squeeze(1)

    def forward(self, statements):
        return self.score_nary(statements)
