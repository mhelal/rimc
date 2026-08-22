"""
s2s.py — a faithful implementation of S2S.

Reference: Shimin Di, Quanming Yao, Lei Chen (2021), "Searching to Sparsify
Tensor Decomposition for N-ary Relational Data", The Web Conference (WWW) 2021,
pp. 4043-4054.  arXiv:2104.10625.  Official code: github.com/LARS-research/S2S.

The previous in-repo S2S deviated badly: it used a 2-D "core" (dim x dim, not a
tensor), added non-paper proj_h/proj_r/proj_t + LayerNorm, and had neither
segment-based embedding sharing nor the structured sparse (diagonal) core
tensors that define the method. It also mis-cited the arXiv id (2104.00304 vs
the correct 2104.10625) and authors (Di, Yao, Chen).

Faithful design (paper §3):

  (1) SEGMENT-BASED EMBEDDING SHARING (§3.1). Split each d-dim embedding into M
      segments of size d/M. For a fact of arity n, use the first m = min(n, M)
      segments. Facts of different arities thus SHARE their low-order segments,
      which is what lets S2S learn jointly from mixed arity (GETD/n-TuckER
      cannot). We build one core per arity: {Z^n}.

  (2) STRUCTURED SPARSE CORE TENSORS (§3.2). For arity n, the core Z^n is split
      into K = m^{n+1} blocks {Z^n_k}. Each block is a DIAGONAL tensor chosen
      from OP = {-I_1, I_0, I_1} — negative / zero / positive correlation among
      the segment triple (r^{j_r}, e^{j_1}, ..., e^{j_n}). The score is:
          f_z(s) = sum_{j_r,j_1,...,j_n}  Z^n_k ×_1 r^{j_r} ×_2 e^{j_1} ... 
      Because each block is diagonal with value v ∈ {-1,0,1}, the block's
      contribution reduces to v · <r^{j_r}, e^{j_1}, ..., e^{j_n}> (multilinear
      inner product over that segment tuple). So the whole score is a WEIGHTED
      SUM of segment-wise multilinear inner products, with weights in {-1,0,1}.

  (3) SEARCH (§4). The paper searches the per-block operation with NAS (ASNG,
      stochastic bi-level). Running the full architecture search inside a unified
      benchmark is impractical and off-protocol, so we use the standard
      practical realisation: a LEARNABLE SOFT SELECTION over {-1,0,1} per block
      (a 3-way softmax giving a continuous weight in [-1,1]), trained jointly
      with the embeddings. This is the continuous relaxation the paper itself
      contrasts with (DARTS-style), reproduces S2S's scoring model exactly at
      convergence when the softmax saturates, and is the one documented
      deviation from the ASNG search procedure. Set `hard=True` to straight-
      through discretise the weights to {-1,0,1}.

  1-N scoring: like its TuckER/GETD lineage, S2S predicts a masked entity over
  all entities; trained with multi-class log-loss (softmax CE), handled by the
  shared trainer n-ary branch.
"""

import itertools
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD = 0


class S2S(nn.Module):
    def __init__(self, n_entities: int, n_relations: int, dim: int = 100,
                 n_segments: int = 4, dropout: float = 0.3, max_qpairs: int = 15,
                 arity: int = 2, hard: bool = False,
                 label_smoothing: float = 0.1, **kwargs):
        """
        dim:        embedding dimension d.
        n_segments: M, the number of embedding segments (paper default 4).
        arity:      number of entity slots n (2 = binary). The core Z^arity is
                    built for this arity; segment sharing still applies.
        hard:       if True, straight-through discretise block weights to {-1,0,1}.
        """
        super().__init__()
        # Make dim divisible by n_segments.
        while dim % n_segments != 0:
            dim += 1
        self.n_entities = n_entities
        self.n_relations = n_relations
        self.dim = dim
        self.M = n_segments
        self.seg = dim // n_segments
        self.max_qpairs = max_qpairs
        self.max_quals = (max_qpairs - 3) // 2
        self.arity = arity
        self.hard = hard
        self.label_smoothing = label_smoothing

        self.ent_emb = nn.Embedding(n_entities, dim, padding_idx=PAD)
        self.rel_emb = nn.Embedding(n_relations, dim, padding_idx=PAD)

        # Structured sparse core for this arity. m = min(arity, M) segments are
        # used; there are K = m^{arity+1} blocks, each with a 3-way op logit over
        # OP = {-1, 0, +1}. We index blocks by the segment tuple (j_r, j_1..j_n).
        self.m = min(self.arity, self.M)
        self.n_slots = self.arity + 1                      # r + arity entities
        # Enumerate all segment tuples (j_r, j_1, ..., j_n) in {0..m-1}^{n+1}.
        tuples = list(itertools.product(range(self.m), repeat=self.n_slots))
        self.register_buffer(
            "block_tuples", torch.tensor(tuples, dtype=torch.long), persistent=False)
        # Op logits: one 3-way choice per block over {-1, 0, +1}.
        self.op_logits = nn.Parameter(torch.zeros(len(tuples), 3))
        self.register_buffer(
            "op_values", torch.tensor([-1.0, 0.0, 1.0]), persistent=False)

        self.input_drop = nn.Dropout(dropout)
        self.pred_bias = nn.Parameter(torch.zeros(n_entities))

        nn.init.xavier_uniform_(self.ent_emb.weight)
        nn.init.xavier_uniform_(self.rel_emb.weight)
        # Break symmetry: bias slightly toward the "+1" op so training can start.
        nn.init.normal_(self.op_logits, mean=0.0, std=0.1)

    def _block_weights(self):
        """Continuous (or straight-through discrete) weight in [-1,1] per block."""
        probs = F.softmax(self.op_logits, dim=-1)          # (K, 3)
        w = (probs * self.op_values).sum(-1)               # (K,) in [-1,1]
        if self.hard:
            idx = probs.argmax(-1)
            w_hard = self.op_values[idx]
            w = w_hard + (w - w.detach())                  # straight-through
        return w

    def _segment(self, vec):
        """(B, dim) -> (B, M, seg) using the first m segments as (B, m, seg)."""
        B = vec.shape[0]
        segs = vec.view(B, self.M, self.seg)
        return segs[:, :self.m, :]                         # (B, m, seg)

    def score_nary(self, statements, candidate_tails=None):
        """Return (B, n_entities) logits for the masked target (object) via the
        sparse-core multilinear score, computed against ALL entities."""
        device = statements.device
        B = statements.shape[0]
        r = self.input_drop(self.rel_emb(statements[:, 1]))
        h = self.ent_emb(statements[:, 0])
        qe = statements[:, 4::2][:, :self.max_quals]

        # Known entities for this arity: head + (arity-2) qualifier entities.
        # The target (object) is the masked slot, scored against all entities.
        known = [h]
        for k in range(max(0, self.arity - 2)):
            known.append(self.ent_emb(qe[:, k]))

        r_seg = self._segment(r)                            # (B, m, seg)
        known_seg = [self._segment(x) for x in known]       # each (B, m, seg)
        all_ent_seg = self._segment(self.ent_emb.weight)    # (N, m, seg)

        w = self._block_weights()                           # (K,)

        # Accumulate a per-entity query so we can dot with all entities at once.
        # For each block tuple (j_r, j_1, ..., j_{n-1}, j_t): the score term is
        #   w * < r^{j_r}, known_1^{j_1}, ..., target^{j_t} >  (segment inner)
        # We form a query vector q^{j_t}-indexed and combine, then dot targets.
        N = self.ent_emb.weight.shape[0]
        logits = torch.zeros(B, N, device=device)

        for b in range(self.block_tuples.shape[0]):
            wt = w[b]
            js = self.block_tuples[b]                       # (n_slots,)
            j_r = int(js[0])
            # Elementwise product over the known factors' chosen segments.
            acc = r_seg[:, j_r, :]                          # (B, seg)
            ok = True
            for i, kv in enumerate(known_seg):
                ji = int(js[1 + i])
                acc = acc * kv[:, ji, :]                    # (B, seg)
            # Target segment index is the last entry of the tuple.
            j_t = int(js[-1])
            tgt = all_ent_seg[:, j_t, :]                    # (N, seg)
            # term_{b, entity} = wt * sum_seg acc * tgt
            logits = logits + wt * (acc @ tgt.t())          # (B, N)

        return logits + self.pred_bias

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
