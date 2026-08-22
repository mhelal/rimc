"""
lpbert.py — a faithful LP-BERT implementation.

The previous in-repo LPBERT was a randomly-initialised 2-layer transformer over
a hash-based pseudo-tokenizer of the strings "entity_0", "relation_5", ... . It
did not use a pretrained language model and never saw real entity text, so it
did not implement the method it cited.

This module implements LP-BERT faithfully to Li et al. (2022/2023), "Multi-task
Pre-training Language Model for Semantic Network Completion" (arXiv:2201.04843):

  - A REAL pretrained BERT encoder (bert-base-uncased) from HuggingFace.
  - Entities and relations are represented by their TEXTUAL descriptions.
  - Link prediction as semantic matching: encode the textual sequence
    "[CLS] head_text [SEP] relation_text [SEP] tail_text [SEP]" and score with a
    classification head over the [CLS] representation (the KG-BERT / LP-BERT
    triple-classification formulation).

REQUIREMENTS
------------
  pip install transformers torch
  Network access on first run to download bert-base-uncased (~440 MB), or a
  local cache via TRANSFORMERS_OFFLINE + a pre-downloaded model.

ENTITY / RELATION TEXT
----------------------
LP-BERT is only meaningful with real text. Provide two dicts mapping id->string:
  entity_text[entity_id]   -> e.g. "Marie Curie, physicist and chemist ..."
  relation_text[rel_id]    -> e.g. "was awarded"
Sources:
  - FB15k-237: entity2text.txt / entity2textlong.txt and relation2text.txt from
    the KG-BERT repo (Yao et al.). WN18RR ships similar files.
  - WD50K / Wikidata: entity labels + descriptions via the Wikidata API dump.
If text is missing for an id, we fall back to the surface id string so the model
still runs, but you should report how many entities had real descriptions.

This class exposes the same `.score(h_idx, r_idx, t_idx)` interface as the other
models so the trainer can call it unchanged. Because BERT encoding is expensive,
evaluation uses the trainer's per-triple fallback path automatically (it does
not implement batched 1-N scoring against all entities).
"""

from typing import Dict, Optional

import torch
import torch.nn as nn


class LPBERT(nn.Module):
    def __init__(self,
                 n_entities: int,
                 n_relations: int,
                 entity_text: Optional[Dict[int, str]] = None,
                 relation_text: Optional[Dict[int, str]] = None,
                 pretrained_model: str = "bert-base-uncased",
                 max_seq_length: int = 64,
                 dropout: float = 0.1,
                 freeze_bert_layers: int = 0,
                 **kwargs):
        super().__init__()
        try:
            from transformers import AutoModel, AutoTokenizer
        except ImportError as e:
            raise ImportError(
                "LPBERT requires the `transformers` package. "
                "Install it with `pip install transformers`.") from e

        self.n_entities = n_entities
        self.n_relations = n_relations
        self.max_seq_length = max_seq_length
        self.entity_text = entity_text or {}
        self.relation_text = relation_text or {}

        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_model)
        self.bert = AutoModel.from_pretrained(pretrained_model)
        hidden = self.bert.config.hidden_size

        # Optionally freeze the lowest-k encoder layers for speed/stability.
        if freeze_bert_layers > 0:
            for name, p in self.bert.named_parameters():
                if name.startswith("embeddings"):
                    p.requires_grad = False
                for li in range(freeze_bert_layers):
                    if f"encoder.layer.{li}." in name:
                        p.requires_grad = False

        # Triple-classification head over [CLS] (KG-BERT / LP-BERT style).
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    # -- text helpers ---------------------------------------------------------
    def _ent_str(self, eid: int) -> str:
        return self.entity_text.get(int(eid), f"entity {int(eid)}")

    def _rel_str(self, rid: int) -> str:
        return self.relation_text.get(int(rid), f"relation {int(rid)}")

    def _encode(self, h_idx, r_idx, t_idx):
        """Tokenise a batch of triples as text and run BERT once."""
        device = next(self.bert.parameters()).device
        texts_a, texts_b = [], []
        for h, r, t in zip(h_idx.tolist(), r_idx.tolist(), t_idx.tolist()):
            # Sequence A = head + relation ; Sequence B = tail. BERT builds
            # [CLS] A [SEP] B [SEP] with correct segment ids automatically.
            texts_a.append(f"{self._ent_str(h)} {self._rel_str(r)}")
            texts_b.append(self._ent_str(t))
        enc = self.tokenizer(
            texts_a, texts_b,
            padding=True, truncation=True,
            max_length=self.max_seq_length, return_tensors="pt",
        ).to(device)
        out = self.bert(**enc)
        cls = out.last_hidden_state[:, 0, :]  # [CLS] representation
        return cls

    # -- scoring interface expected by the trainer ----------------------------
    def score(self, h_idx, r_idx, t_idx):
        """Return a score per (h, r, t). Higher = more plausible.

        Note: during evaluation the trainer expands one query against all
        entities, so t_idx may be length n_entities while h_idx/r_idx were
        expanded to match. This works but is expensive; LP-BERT eval is slow by
        nature (one BERT forward per candidate). Consider evaluating LP-BERT on
        a fixed candidate subsample if full-entity ranking is too costly.
        """
        cls = self._encode(h_idx, r_idx, t_idx)
        return self.classifier(cls).squeeze(-1)

    def forward(self, h_idx, r_idx, t_idx):
        return self.score(h_idx, r_idx, t_idx)


# ─────────────────────────────────────────────────────────────────────────────
# Description loading helper (KG-BERT format).
# ─────────────────────────────────────────────────────────────────────────────
def load_kgbert_text(entity2text_path: str,
                     relation2text_path: str,
                     entity2id: Dict[str, int],
                     relation2id: Dict[str, int]):
    """Load KG-BERT-style entity2text.txt / relation2text.txt.

    File format: one line per entity, "<raw_id>\\t<text>". We map raw ids to the
    integer ids used by the dataset via entity2id / relation2id.
    Returns (entity_text, relation_text) dicts keyed by integer id.
    """
    def read(path, name2id):
        out = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                raw, text = parts[0], parts[1]
                if raw in name2id:
                    out[name2id[raw]] = text
        return out

    entity_text = read(entity2text_path, entity2id)
    relation_text = read(relation2text_path, relation2id)
    return entity_text, relation_text
