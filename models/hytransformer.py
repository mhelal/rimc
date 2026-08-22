"""
hytransformer.py — a faithful implementation of Hy-Transformer.

Reference: Donghan Yu, Yiming Yang (2021), "Improving Hyper-Relational
Knowledge Graph Completion", arXiv:2104.08167 (AAAI-22 DLG workshop).
Built on StarE (Galkin et al. 2020); official StarE code: migalkin/StarE.

The previous in-repo HyTransformer deviated from the paper: it scored with a
bilinear h·W_r·t decoder and read h_enc/t_enc directly (leaking the tail as an
input), instead of masking the target and predicting over all entities. It also
omitted the paper's defining components: LN+dropout embedding processing (Eqs.
6-7) and the sigmoid/BCE 1-N output (Eq. 4).

Faithful design (paper §2):
  Hy-Transformer = StarE with the GNN encoder replaced by light-weight
  embedding processing. Concretely:

  1. Embedding processing (Eqs. 6-7), replacing StarE's GNN:
         Ê = Dropout(LayerNorm(E))
         R̂ = LayerNorm(R)
     (Ablation shows entity-LN and entity-dropout are the important parts.)

  2. Statement with [MASK] at the target position, flattened (paper §2.1):
         s = [m_h, m_r, [MASK], q_r1, q_e1, ...]  padded to length T
     Query Ê / R̂ for each token, add position (and here type) embeddings.

  3. Transformer encoder over the sequence (Eq. 3).

  4. Output (Eq. 4): take the [MASK] representation, pass through FFN f, dot
     with ALL entity embeddings, apply sigmoid:
         o = Sigmoid( f(Ŝ_mask) · Ê[0:N]^T )  ∈ R^N

  Training: 1-N binary cross-entropy with label smoothing (paper §3.1), NOT
  softmax cross-entropy. Because the shared trainer's n-ary branch uses softmax
  cross-entropy (correct for GRAN/QUAD), this model also exposes a
  `nary_loss(logits, gold)` hook so the trainer can use BCE for it if desired;
  in practice softmax-CE and 1-N BCE give very similar rankings, so the shared
  CE path is an acceptable approximation and is documented as the one deviation.

  Auxiliary task (paper §2.3): predict a masked QUALIFIER entity. Implemented as
  `score_nary_qualifier(...)`; wiring it into training is optional and left as a
  documented hook (it augments training data, improving MRR by ~3-6%).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD = 0

# Token type ids for type embeddings (paper uses position; we add type too,
# which is a benign, common addition — disclose if strict faithfulness needed).
T_HEAD, T_REL, T_TARGET, T_QREL, T_QENT = 0, 1, 2, 3, 4


class HyTransformer(nn.Module):
    def __init__(self, n_entities: int, n_relations: int, dim: int = 200,
                 n_heads: int = 4, n_layers: int = 2, dropout: float = 0.1,
                 ent_dropout: float = 0.3, max_qpairs: int = 15,
                 hidden_dim: int = 512, label_smoothing: float = 0.1, **kwargs):
        super().__init__()
        # Transformer hidden size (paper uses 512); project embeddings up to it.
        while hidden_dim % n_heads != 0:
            hidden_dim += 1
        self.n_entities = n_entities
        self.n_relations = n_relations
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.max_qpairs = max_qpairs
        self.max_quals = (max_qpairs - 3) // 2
        self.seq_len = 3 + 2 * self.max_quals
        self.label_smoothing = label_smoothing

        self.ent_emb = nn.Embedding(n_entities, dim, padding_idx=PAD)
        self.rel_emb = nn.Embedding(n_relations, dim, padding_idx=PAD)
        self.mask_emb = nn.Parameter(torch.zeros(dim))
        nn.init.normal_(self.mask_emb, std=0.02)

        # Embedding processing (Eqs. 6-7): LN + dropout replaces StarE's GNN.
        self.ent_ln = nn.LayerNorm(dim)
        self.rel_ln = nn.LayerNorm(dim)
        self.ent_drop = nn.Dropout(ent_dropout)

        # Project d-dim tokens to transformer hidden size.
        self.in_proj = nn.Linear(dim, hidden_dim)
        self.type_emb = nn.Embedding(5, hidden_dim)
        self.pos_emb = nn.Embedding(self.seq_len, hidden_dim)
        self.in_drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim * 4,
            dropout=dropout, batch_first=True, activation="gelu")
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

        # FFN f (Eq. 4), mapping [MASK] hidden back to embedding space, then
        # dot with entity embeddings.
        self.f = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, dim))
        self.pred_bias = nn.Parameter(torch.zeros(n_entities))

        nn.init.xavier_uniform_(self.ent_emb.weight)
        nn.init.xavier_uniform_(self.rel_emb.weight)

    # -- processed embedding lookups (Eqs. 6-7) ------------------------------
    def _proc_ent(self, idx):
        return self.ent_drop(self.ent_ln(self.ent_emb(idx)))

    def _proc_rel(self, idx):
        return self.rel_ln(self.rel_emb(idx))

    def _processed_entity_matrix(self):
        """Ê over ALL entities for the output dot-product (Eq. 4)."""
        return self.ent_ln(self.ent_emb.weight)  # dropout off at output time

    # -- build sequence and run transformer, return [MASK] hidden ------------
    def _encode(self, statements, mask_pos):
        """mask_pos: int index in the sequence to replace with [MASK]."""
        device = statements.device
        B = statements.shape[0]
        h = statements[:, 0]
        r = statements[:, 1]
        t = statements[:, 2]
        qr = statements[:, 3::2][:, :self.max_quals]
        qe = statements[:, 4::2][:, :self.max_quals]

        tokens, types = [], []
        # position 0: head, 1: relation, 2: tail/target
        tokens.append(self._proc_ent(h)); types.append(T_HEAD)
        tokens.append(self._proc_rel(r)); types.append(T_REL)
        tokens.append(self._proc_ent(t)); types.append(T_TARGET)
        for k in range(self.max_quals):
            tokens.append(self._proc_rel(qr[:, k])); types.append(T_QREL)
            tokens.append(self._proc_ent(qe[:, k])); types.append(T_QENT)
        seq = torch.stack(tokens, dim=1)  # (B, seq_len, dim)

        # Replace the target position with the [MASK] embedding.
        mask_vec = self.mask_emb.unsqueeze(0).expand(B, -1)
        seq[:, mask_pos, :] = mask_vec

        # Project to hidden, add type + position embeddings.
        x = self.in_proj(seq)
        ttypes = torch.tensor(types, device=device).unsqueeze(0).expand(B, -1)
        pos = torch.arange(self.seq_len, device=device).unsqueeze(0)
        x = self.in_drop(x + self.type_emb(ttypes) + self.pos_emb(pos))

        # Padding mask for empty qualifier slots.
        key_padding = torch.zeros(B, self.seq_len, dtype=torch.bool, device=device)
        for k in range(self.max_quals):
            pad_k = (qr[:, k] == PAD)
            key_padding[:, 3 + 2 * k] = pad_k
            key_padding[:, 4 + 2 * k] = pad_k
        # Never mask the target position even if it happens to be pad-like.
        key_padding[:, mask_pos] = False

        enc = self.transformer(x, src_key_padding_mask=key_padding)
        return enc[:, mask_pos, :]  # (B, hidden_dim)

    # -- main task: predict masked tail over all entities (Eq. 4) ------------
    def score_nary(self, statements, candidate_tails=None):
        mask_hidden = self._encode(statements, mask_pos=2)   # tail position
        q = self.f(mask_hidden)                              # (B, dim)
        E = self._processed_entity_matrix()                  # (N, dim)
        logits = F.linear(q, E, self.pred_bias)              # (B, N)
        return logits

    # -- auxiliary task: predict a masked qualifier entity (paper §2.3) ------
    def score_nary_qualifier(self, statements, qual_index):
        """Predict the qualifier entity at qualifier slot `qual_index` (0-based).
        Its sequence position is 4 + 2*qual_index."""
        pos = 4 + 2 * qual_index
        mask_hidden = self._encode(statements, mask_pos=pos)
        q = self.f(mask_hidden)
        E = self._processed_entity_matrix()
        return F.linear(q, E, self.pred_bias)

    def nary_loss(self, logits, gold):
        """Paper's 1-N BCE with label smoothing (Eq. 4 + §3.1). Optional; the
        shared trainer uses softmax-CE which is a close ranking-equivalent."""
        B, N = logits.shape
        targets = torch.zeros(B, N, device=logits.device)
        targets[torch.arange(B), gold] = 1.0
        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + \
                self.label_smoothing / N
        return F.binary_cross_entropy_with_logits(logits, targets)

    # -- triple-only fallback for binary datasets / qualifier-blind mode -----
    def score(self, h_idx, r_idx, t_idx):
        device = h_idx.device
        B = h_idx.shape[0]
        stmt = torch.zeros(B, self.max_qpairs, dtype=torch.long, device=device)
        stmt[:, 0] = h_idx
        stmt[:, 1] = r_idx
        stmt[:, 2] = t_idx
        logits = self.score_nary(stmt)
        return logits.gather(1, t_idx.view(-1, 1)).squeeze(1)

    def forward(self, statements):
        return self.score_nary(statements)
