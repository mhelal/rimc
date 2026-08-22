"""
nary_datasets.py — hyper-relational (n-ary) datasets for the RIMC benchmark.

Provides WD50K, WD50K(33/66/100) and JF17K in the StarE "statement" format:

    statement = [h, r, t, qr1, qe1, qr2, qe2, ...]  padded to MAX_QPAIRS

where positions 0,1,2 are the primary triple, odd positions >=3 are qualifier
relations and even positions >=4 are qualifier entities. Unused slots hold a
PAD id (0). Entities and relations share one vocabulary each across main
triples and qualifiers (an entity may appear as t or as a qualifier value).

This module is intentionally separate from the binary `kg_datasets.py` so the
existing triple pipeline is untouched. Hyper-relational models consume the
`statements` array; triple-only models can consume `statements[:, :3]`.

Design references: Galkin et al. (StarE, EMNLP 2020); the StarE/QUAD/
Hy-Transformer repositories, which all use this padded-statement layout.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np

# Where processed datasets live. Mirrors kg_datasets.DATA_DIR layout.
# This module lives in datasets/, so parent.parent is the project root — the
# same convention kg_datasets.py uses (its DATA_DIR is <root>/data).
DATA_DIR = Path(__file__).resolve().parent.parent / "data_nary"
DATA_DIR.mkdir(parents=True, exist_ok=True)

PAD = 0                    # padding id (reserved) in both vocabularies
DEFAULT_MAX_QPAIRS = 15    # 3 + 2*6 -> up to 6 qualifiers (WD50K/JF17K default)


# ─────────────────────────────────────────────────────────────────────────────
# Raw statement parsing
# ─────────────────────────────────────────────────────────────────────────────
def _parse_statement_line(line: str) -> Optional[List[str]]:
    """Parse one raw statement line into a flat token list.

    Accepts the common StarE-repo layouts:
      - comma-separated: h,r,t,qr1,qe1,...
      - tab/space-separated: h<TAB>r<TAB>t<TAB>qr1<TAB>qe1 ...
    Returns a list of string tokens [h, r, t, qr, qe, ...] or None if the line
    is blank/malformed. The list length must be odd and >= 3.
    """
    line = line.strip()
    if not line:
        return None
    if "," in line:
        parts = [p.strip() for p in line.split(",") if p.strip() != ""]
    else:
        parts = line.split()
    if len(parts) < 3:
        return None
    # A valid statement has 3 + 2k tokens (k qualifier pairs) -> odd length.
    if len(parts) % 2 == 0:
        # Drop a trailing dangling qualifier relation with no value.
        parts = parts[:-1]
    return parts


def _read_raw_statements(path: Path) -> List[List[str]]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            toks = _parse_statement_line(line)
            if toks:
                out.append(toks)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Vocabulary + encoding to padded integer statements
# ─────────────────────────────────────────────────────────────────────────────
def _build_vocab(raw_splits: List[List[List[str]]]) -> Tuple[Dict, Dict]:
    """Build shared entity and relation vocabularies from all splits.

    Positions 0 (h) and 2 (t) and even>=4 (qualifier values) are ENTITIES.
    Positions 1 (r) and odd>=3 (qualifier relations) are RELATIONS.
    Id 0 is reserved for PAD in both vocabularies.
    """
    ent2id = {"__PAD__": PAD}
    rel2id = {"__PAD__": PAD}
    for split in raw_splits:
        for toks in split:
            for i, tok in enumerate(toks):
                is_relation = (i == 1) or (i >= 3 and i % 2 == 1)
                table = rel2id if is_relation else ent2id
                if tok not in table:
                    table[tok] = len(table)
    return ent2id, rel2id


def _encode_split(raw: List[List[str]], ent2id: Dict, rel2id: Dict,
                  max_qpairs: int) -> np.ndarray:
    """Encode raw string statements into a padded (N, max_qpairs) int array."""
    N = len(raw)
    arr = np.full((N, max_qpairs), PAD, dtype=np.int64)
    for n, toks in enumerate(raw):
        toks = toks[:max_qpairs]  # truncate over-long facts
        for i, tok in enumerate(toks):
            is_relation = (i == 1) or (i >= 3 and i % 2 == 1)
            arr[n, i] = (rel2id if is_relation else ent2id).get(tok, PAD)
    return arr


def save_nary_dataset(name: str, splits: Dict[str, np.ndarray],
                      ent2id: Dict, rel2id: Dict, max_qpairs: int):
    out_dir = DATA_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "valid", "test"):
        np.save(out_dir / f"{sp}.npy", splits[sp])
    with open(out_dir / "entity2id.json", "w") as f:
        json.dump(ent2id, f)
    with open(out_dir / "relation2id.json", "w") as f:
        json.dump(rel2id, f)
    meta = {"name": name, "max_qpairs": max_qpairs,
            "n_entities": len(ent2id), "n_relations": len(rel2id),
            "n_train": int(splits["train"].shape[0]),
            "n_valid": int(splits["valid"].shape[0]),
            "n_test": int(splits["test"].shape[0])}
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[{name}] saved: {meta['n_train']}/{meta['n_valid']}/{meta['n_test']} "
          f"stmts | {meta['n_entities']} ent | {meta['n_relations']} rel | "
          f"max_qpairs={max_qpairs}")


def _load_nary_from_disk(name: str) -> Dict:
    out_dir = DATA_DIR / name
    meta = json.loads((out_dir / "meta.json").read_text())
    ent2id = json.loads((out_dir / "entity2id.json").read_text())
    rel2id = json.loads((out_dir / "relation2id.json").read_text())
    return {
        "name": name,
        "train": np.load(out_dir / "train.npy"),
        "valid": np.load(out_dir / "valid.npy"),
        "test": np.load(out_dir / "test.npy"),
        "entity2id": ent2id,
        "relation2id": rel2id,
        "n_entities": meta["n_entities"],
        "n_relations": meta["n_relations"],
        "max_qpairs": meta["max_qpairs"],
        "is_nary": True,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Loaders. Point RAW_DIRS at the folder holding train/valid/test statement
# files for each dataset (downloaded from the StarE / QUAD repos on your
# machine, since this sandbox has no network).
# ─────────────────────────────────────────────────────────────────────────────
# Expected layout, per dataset, one of:
#   <raw_root>/<name>/train.txt (valid.txt, test.txt)
#   <raw_root>/<name>/statements/{train,valid,test}.txt
RAW_ROOT = Path(__file__).resolve().parent.parent / "raw_nary"

# Remote sources for auto-download. WD50K and its density splits live in the
# StarE repo; JF17K lives in the QUAD repo (StarE-compatible statement format).
# All are plain text on raw.githubusercontent, so they fetch directly.
_STARE_BASE = "https://raw.githubusercontent.com/migalkin/StarE/master/data/clean"
# The WD50K family lives in the StarE repo at
# data/clean/<name>/statements/{train,valid,test}.txt (documented, verified).
# JF17K is intentionally NOT auto-downloaded: its StarE-format files are not at a
# single confirmed raw URL (repos ship it variously as .json+vocab or other
# paths), so we require manual placement to avoid fetching the wrong format.
NARY_REMOTE = {
    "wd50k":     f"{_STARE_BASE}/wd50k/statements",
    "wd50k_33":  f"{_STARE_BASE}/wd50k_33/statements",
    "wd50k_66":  f"{_STARE_BASE}/wd50k_66/statements",
    "wd50k_100": f"{_STARE_BASE}/wd50k_100/statements",
    # jf17k: manual placement only (format/path not verified for auto-download).
}


def _download_nary(raw_dirname: str, dest_dir: Path) -> bool:
    """Fetch train/valid/test statement files for one dataset into dest_dir.

    Returns True if all three splits are present afterward. Uses only the
    published StarE/QUAD repositories — real data, no synthesis.
    """
    base = NARY_REMOTE.get(raw_dirname)
    if base is None:
        return False
    import urllib.request
    dest_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid", "test"):
        out = dest_dir / f"{split}.txt"
        if out.exists() and out.stat().st_size > 0:
            continue
        url = f"{base}/{split}.txt"
        try:
            print(f"  [{raw_dirname}] downloading {split}.txt from StarE/QUAD...")
            urllib.request.urlretrieve(url, out)
            if out.stat().st_size == 0:
                out.unlink(missing_ok=True)
        except Exception as e:
            print(f"  [{raw_dirname}] could not download {split}.txt: {e}")
    return all((dest_dir / f"{s}.txt").exists() for s in ("train", "valid", "test"))


def _find_split_files(name_dir: Path) -> Dict[str, Path]:
    """Locate train/valid/test files under a dataset dir, tolerating a
    nested statements/ subfolder and .txt/.csv extensions."""
    candidates = [name_dir, name_dir / "statements"]
    result = {}
    for split in ("train", "valid", "test"):
        found = None
        for base in candidates:
            for ext in (".txt", ".csv", ""):
                p = base / f"{split}{ext}"
                if p.exists():
                    found = p
                    break
            if found:
                break
        if not found:
            raise FileNotFoundError(
                f"Could not find {split} file for {name_dir.name} under "
                f"{name_dir} or {name_dir/'statements'}. Place the StarE-format "
                f"statement files there.")
        result[split] = found
    return result


def _build_nary_dataset(name: str, raw_dirname: str,
                        max_qpairs: int = DEFAULT_MAX_QPAIRS,
                        force_rebuild: bool = False) -> Dict:
    if not force_rebuild and (DATA_DIR / name / "meta.json").exists():
        print(f"[{name}] loading n-ary dataset from disk...")
        return _load_nary_from_disk(name)

    name_dir = RAW_ROOT / raw_dirname
    # Auto-download from the published StarE/QUAD repos if not already present.
    if not name_dir.exists() or not any(name_dir.rglob("*.txt")):
        print(f"[{name}] raw data not found; attempting download from "
              f"StarE/QUAD...")
        got = _download_nary(raw_dirname, name_dir)
        if not got:
            raise FileNotFoundError(
                f"[{name}] could not obtain StarE-format statements "
                f"automatically. Place them manually in {name_dir}/ "
                f"(train/valid/test.txt). Sources: WD50K family -> "
                f"github.com/migalkin/StarE (data/clean/<name>/statements); "
                f"JF17K -> github.com/HarryShomer/QUAD. See NARY_DATASET_DESIGN.md.")

    files = _find_split_files(name_dir)
    raw_train = _read_raw_statements(files["train"])
    raw_valid = _read_raw_statements(files["valid"])
    raw_test = _read_raw_statements(files["test"])

    ent2id, rel2id = _build_vocab([raw_train, raw_valid, raw_test])
    splits = {
        "train": _encode_split(raw_train, ent2id, rel2id, max_qpairs),
        "valid": _encode_split(raw_valid, ent2id, rel2id, max_qpairs),
        "test": _encode_split(raw_test, ent2id, rel2id, max_qpairs),
    }
    save_nary_dataset(name, splits, ent2id, rel2id, max_qpairs)
    return _load_nary_from_disk(name)


def load_wd50k(force_rebuild=False):
    return _build_nary_dataset("wd50k", "wd50k", force_rebuild=force_rebuild)


def load_wd50k_33(force_rebuild=False):
    return _build_nary_dataset("wd50k_33", "wd50k_33", force_rebuild=force_rebuild)


def load_wd50k_66(force_rebuild=False):
    return _build_nary_dataset("wd50k_66", "wd50k_66", force_rebuild=force_rebuild)


def load_wd50k_100(force_rebuild=False):
    return _build_nary_dataset("wd50k_100", "wd50k_100", force_rebuild=force_rebuild)


def load_jf17k(force_rebuild=False):
    # JF17K has no official valid split in some releases; if valid is missing,
    # _find_split_files will raise and you can carve a valid split from train.
    return _build_nary_dataset("jf17k", "jf17k", force_rebuild=force_rebuild)


NARY_LOADERS = {
    "wd50k": load_wd50k,
    "wd50k_33": load_wd50k_33,
    "wd50k_66": load_wd50k_66,
    "wd50k_100": load_wd50k_100,
    "jf17k": load_jf17k,
}


def load_nary_dataset(name: str, force_rebuild=False) -> Dict:
    if name not in NARY_LOADERS:
        raise ValueError(f"Unknown n-ary dataset '{name}'. "
                         f"Choose from {list(NARY_LOADERS)}")
    return NARY_LOADERS[name](force_rebuild=force_rebuild)


# ─────────────────────────────────────────────────────────────────────────────
# NaryKGDataset — wrapper analogous to KGDataset but for padded statements.
# ─────────────────────────────────────────────────────────────────────────────
class NaryKGDataset:
    """Wrapper over a padded-statement n-ary dataset.

    Exposes:
      - train / valid / test : (N, max_qpairs) int arrays
      - n_entities, n_relations, max_qpairs
      - true_tails : filtered index keyed by the FULL statement context
                     (h, r, sorted(qualifiers)) -> {t}, so filtered evaluation
                     respects qualifiers (two facts with the same (h,r,t) but
                     different qualifiers are distinct).
      - get_negative_samples : corrupt the tail (position 2) only, the standard
                     object-prediction setup for hyper-relational LP.
      - with_qualifiers flag : if False, statements are truncated to triples,
                     enabling Ablation B (qualifier-blind runs of the same model).
    """

    def __init__(self, dataset: Dict, with_qualifiers: bool = True):
        self.name = dataset["name"]
        self.n_entities = dataset["n_entities"]
        self.n_relations = dataset["n_relations"]
        self.max_qpairs = dataset["max_qpairs"]
        self.with_qualifiers = with_qualifiers
        self.entity2id = dataset.get("entity2id", {})
        self.relation2id = dataset.get("relation2id", {})

        def prep(arr):
            arr = np.asarray(arr, dtype=np.int64)
            if not with_qualifiers:
                # Zero out everything past the primary triple.
                out = np.full_like(arr, PAD)
                out[:, :3] = arr[:, :3]
                return out
            return arr

        self.train = prep(dataset["train"])
        self.valid = prep(dataset["valid"])
        self.test = prep(dataset["test"])
        self.true_tails = self._build_true_index()

    # -- filtered index keyed by full qualifier context -----------------------
    @staticmethod
    def _context_key(stmt: np.ndarray) -> Tuple:
        """Key = (h, r, frozenset of (qr, qe) qualifier pairs). Tail excluded."""
        h, r = int(stmt[0]), int(stmt[1])
        quals = []
        i = 3
        while i + 1 < len(stmt):
            qr, qe = int(stmt[i]), int(stmt[i + 1])
            if qr != PAD or qe != PAD:
                quals.append((qr, qe))
            i += 2
        return (h, r, frozenset(quals))

    def _build_true_index(self) -> Dict:
        idx = {}
        for split in (self.train, self.valid, self.test):
            for stmt in split:
                key = self._context_key(stmt)
                idx.setdefault(key, set()).add(int(stmt[2]))
        return idx

    # -- negative sampling: corrupt tail only ---------------------------------
    def get_negative_samples(self, batch: np.ndarray, k_neg: int) -> np.ndarray:
        if len(batch) == 0:
            return np.empty((0, self.max_qpairs), dtype=np.int64)
        B = len(batch)
        neg = np.tile(batch, (k_neg, 1))
        for i in range(B * k_neg):
            stmt = batch[i % B]
            key = self._context_key(stmt)
            trues = self.true_tails.get(key, set())
            for _ in range(100):
                cand = np.random.randint(1, self.n_entities)  # skip PAD=0
                if cand not in trues:
                    break
            neg[i, 2] = cand
        return neg


# ─────────────────────────────────────────────────────────────────────────────
# N-ary filtered evaluation (object/tail prediction).
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_nary(model, dataset: "NaryKGDataset", split: str = "test",
                  batch_size: int = 128, device=None, filtered: bool = True):
    """Filtered tail-prediction evaluation for hyper-relational models.

    For each test statement, the model scores every candidate tail given the
    full context (h, r, qualifiers). All OTHER known-true tails for that exact
    qualifier context are masked (filtered setting). Ranking uses average
    tie-breaking, identical in spirit to the corrected binary evaluate().

    The model is expected to expose either:
      - score_nary(statements[B, Q], candidate_tails) -> (B, N) or
      - score(statements[B, Q]) with an internal all-tails head, or
      - a callable returning (B, N) when given a statement batch.
    A per-statement fallback is used if batched scoring is unavailable.
    """
    import torch
    import time

    if device is None:
        device = next(model.parameters()).device
    model.eval()

    eval_data = getattr(dataset, split)
    if len(eval_data) == 0:
        return {"mrr": 0, "hits@1": 0, "hits@3": 0, "hits@10": 0,
                "inference_ms": 0, "n_test_triples": 0}

    N = dataset.n_entities
    ranks = []
    degenerate = 0
    total_time = 0.0

    def score_batch_all_tails(stmt_batch):
        """Return (B, N) scores or None if the model can't do batched n-ary."""
        try:
            if hasattr(model, "score_nary"):
                cand = torch.arange(N, device=device)
                out = model.score_nary(stmt_batch, cand)
                if out.shape == (stmt_batch.shape[0], N):
                    return out
            return None
        except Exception:
            return None

    with torch.no_grad():
        for i in range(0, len(eval_data), batch_size):
            batch_np = eval_data[i:i + batch_size]
            stmt = torch.as_tensor(batch_np, dtype=torch.long, device=device)
            t_start = time.time()

            score_mat = score_batch_all_tails(stmt)

            if score_mat is not None:
                for j in range(stmt.shape[0]):
                    row = score_mat[j]
                    r = _rank_row_nary(row, batch_np[j], dataset, filtered)
                    ranks.append(r[0]); degenerate += r[1]
            else:
                # Fallback: score each candidate tail per statement.
                cand = torch.arange(N, device=device)
                for j in range(stmt.shape[0]):
                    s_j = stmt[j:j + 1].expand(N, -1).clone()
                    s_j[:, 2] = cand
                    if hasattr(model, "score"):
                        row = model.score(s_j)
                    else:
                        row = model(s_j)
                    row = row.view(-1)
                    r = _rank_row_nary(row, batch_np[j], dataset, filtered)
                    ranks.append(r[0]); degenerate += r[1]

            total_time += time.time() - t_start

    import numpy as _np
    ranks = _np.asarray(ranks, dtype=_np.float64)
    n = len(ranks)
    if n == 0 or degenerate >= n:
        return {"mrr": 0.0, "hits@1": 0.0, "hits@3": 0.0, "hits@10": 0.0,
                "inference_ms": round((total_time / max(1, n)) * 1000, 3),
                "n_test_triples": n,
                "error": "degenerate_scores" if degenerate >= n else None}

    return {
        "mrr": round(float(_np.mean(1.0 / ranks)), 4),
        "hits@1": round(float(_np.mean(ranks <= 1)), 4),
        "hits@3": round(float(_np.mean(ranks <= 3)), 4),
        "hits@10": round(float(_np.mean(ranks <= 10)), 4),
        "inference_ms": round((total_time / n) * 1000, 3),
        "n_test_triples": n,
    }


def _rank_row_nary(score_row, stmt_np, dataset, filtered):
    """Average-tie-break filtered rank of the gold tail within score_row."""
    import torch
    gold_idx = int(stmt_np[2])
    gold = score_row[gold_idx].clone()
    if filtered:
        key = dataset._context_key(stmt_np)
        for tt in dataset.true_tails.get(key, ()):  # noqa
            if tt != gold_idx:
                score_row[tt] = float("-inf")
    higher = int((score_row > gold).sum().item())
    ties = int((score_row == gold).sum().item())
    finite = score_row[torch.isfinite(score_row)]
    degen = 1 if (finite.numel() > 1 and
                  torch.allclose(finite.max(), finite.min())) else 0
    return higher + (ties + 1) / 2.0, degen
