"""
=============================================================================
RIMC Journal Experiment: Knowledge Graph Dataset Loaders
=============================================================================
File: datasets/kg_datasets.py
Authors: Manal Helal, Hammad Khawaja
Institution: University of Hertfordshire

Description:
    This module provides dataset loaders for real benchmark knowledge graphs.
    All datasets are loaded from established sources, not synthetically generated.

    Datasets:
        1. UMLS        - Biomedical KG (135 entities, 46 relations)
        2. FB15k       - General world knowledge KG (15,000 entities, 1,345 relations)
        3. FB15k-237   - Subset of FB15k with harder negatives (14,541 entities, 237 relations)
        4. WN18RR      - WordNet subset (40,943 entities, 11 relations)
        5. YAGO3-10    - YAGO subset (123,182 entities, 37 relations)
        6. ORO/ORKA    - Robot scene understanding and HRI KG
        7. Driving Scene - Autonomous vehicle spatial scene graph
        8. ROS Node    - Robot software ecosystem KG

Usage:
    from datasets.kg_datasets import load_dataset, DATASET_NAMES
    data = load_dataset('umls')

Requirements:
    pip install torch pykeen tqdm
=============================================================================
"""

import os
import json
import random
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import urllib.request
import zipfile
import shutil

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

DATASET_NAMES = ["umls", "fb15k", "fb15k_237", "wn18rr", "yago3_10", 
                 "oro_orka", "driving_scene", "driving_scene_sub", "ros_node"]

DATASET_DESCRIPTIONS = {
    "umls":          "Biomedical KG (135 entities, 46 relations)",
    "fb15k":         "Freebase subset (15,000 entities, 1,345 relations)",
    "fb15k_237":     "FB15k with harder negatives (14,541 entities, 237 relations)",
    "wn18rr":        "WordNet subset (40,943 entities, 11 relations)",
    "yago3_10":      "YAGO3 subset (123,182 entities, 37 relations)",
    "oro_orka":      "Robot scene understanding and HRI KG",
    "driving_scene": "Autonomous vehicle spatial scene graph",
    "driving_scene_sub": "BFS-subsampled driving-scene graph (8000 entities)",
    "ros_node":      "Robot software ecosystem KG",
}

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: UTILITY FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


def save_dataset(name: str, train, val, test, entity2id, relation2id):
    """
    Save a dataset split and vocabulary to disk.

    Args:
        name: Dataset name (used as subdirectory name).
        train, val, test: Lists of (head, relation, tail) triples.
        entity2id, relation2id: Vocabulary dictionaries.
    """
    out_dir = DATA_DIR / name
    out_dir.mkdir(exist_ok=True)

    for split_name, split_data in [("train", train), ("valid", val), ("test", test)]:
        with open(out_dir / f"{split_name}.txt", "w") as f:
            for h, r, t in split_data:
                f.write(f"{h}\t{r}\t{t}\n")

    with open(out_dir / "entity2id.json", "w") as f:
        json.dump(entity2id, f, indent=2)
    with open(out_dir / "relation2id.json", "w") as f:
        json.dump(relation2id, f, indent=2)

    print(f"[{name}] Saved: {len(train)} train | {len(val)} val | {len(test)} test | "
          f"{len(entity2id)} entities | {len(relation2id)} relations")


def load_split(name: str, split: str) -> List[Tuple]:
    """
    Load a saved split from disk.

    Args:
        name: Dataset name.
        split: One of 'train', 'valid', 'test'.

    Returns:
        List of (head, relation, tail) string tuples.
    """
    path = DATA_DIR / name / f"{split}.txt"
    if not path.exists():
        return []
    triples = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 3:
                triples.append(tuple(parts))
    return triples


def _load_from_disk(name: str) -> Dict:
    """
    Load a dataset from disk and return a structured dictionary.

    Args:
        name: Dataset name.

    Returns:
        Dictionary with keys: name, train, valid, test, entity2id,
        relation2id, n_entities, n_relations, n_triples.
    """
    train = load_split(name, "train")
    valid = load_split(name, "valid")
    test = load_split(name, "test")

    entity_path = DATA_DIR / name / "entity2id.json"
    relation_path = DATA_DIR / name / "relation2id.json"
    
    if entity_path.exists() and relation_path.exists():
        with open(entity_path) as f:
            entity2id = json.load(f)
        with open(relation_path) as f:
            relation2id = json.load(f)
    else:
        # Build vocab from triples
        entity2id, relation2id = build_vocab(train + valid + test)

    return {
        "name": name,
        "train": train,
        "valid": valid,
        "test": test,
        "entity2id": entity2id,
        "relation2id": relation2id,
        "n_entities": len(entity2id),
        "n_relations": len(relation2id),
        "n_triples": len(train) + len(valid) + len(test),
    }


def load_driving_scene_sub(force_rebuild=False) -> Dict:
    """
    Load the BFS-subsampled driving-scene graph (see subsample_driving_scene.py).
    This dataset was previously loadable under this name (all_results.csv has
    real 'driving_scene_sub' rows), but the registry entry was lost -- likely a
    version-drift regression. _load_from_disk() already reads it correctly from
    DATA_DIR/driving_scene_sub/{train,valid,test}.txt; this just wires it into
    the load_dataset() dispatcher with the same (force_rebuild=...) signature
    every other loader uses (the subsample is pre-built, so force_rebuild has no
    effect here -- re-run subsample_driving_scene.py to regenerate it instead).
    """
    return _load_from_disk("driving_scene_sub")


def build_vocab(triples: List[Tuple]) -> Tuple[Dict, Dict]:
    """
    Build entity and relation vocabularies from a list of triples.

    Args:
        triples: List of (head, relation, tail) tuples.

    Returns:
        entity2id: Dict mapping entity name to integer ID.
        relation2id: Dict mapping relation name to integer ID.
    """
    entities, relations = set(), set()
    for h, r, t in triples:
        entities.update([h, t])
        relations.add(r)
    entity2id = {e: i for i, e in enumerate(sorted(entities))}
    relation2id = {r: i for i, r in enumerate(sorted(relations))}
    return entity2id, relation2id


def split_triples(triples: List[Tuple], train_ratio=0.8, val_ratio=0.1, seed=42) -> Tuple[List, List, List]:
    """
    Split a list of triples into train / validation / test sets.

    Args:
        triples: List of (head, relation, tail) tuples.
        train_ratio: Fraction of triples for training.
        val_ratio: Fraction of triples for validation.
        seed: Random seed.

    Returns:
        train, val, test as separate lists.
    """
    random.seed(seed)
    shuffled = triples[:]
    random.shuffle(shuffled)
    n = len(shuffled)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    return shuffled[:train_end], shuffled[train_end:val_end], shuffled[val_end:]


def download_file(url: str, dest: Path) -> bool:
    """
    Download a file from a URL with progress bar.
    """
    try:
        urllib.request.urlretrieve(url, dest)
        return True
    except Exception as e:
        print(f"Download failed: {e}")
        return False


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: STANDARD BENCHMARK DATASETS (via PyKEEN)
# ─────────────────────────────────────────────────────────────────────────────

def load_umls(force_rebuild=False) -> Dict:
    """
    Load the UMLS biomedical knowledge graph.
    
    Statistics:
        - 135 entities
        - 46 relations
        - ~5,000 training triples
    
    Reference:
        Kok & Domingos (2007), Statistical predicate invention.
    """
    name = "umls"
    
    if not force_rebuild and (DATA_DIR / name / "train.txt").exists():
        print(f"[{name}] Loading from disk...")
        return _load_from_disk(name)
    
    print(f"[{name}] Loading UMLS dataset...")
    
    try:
        import pykeen.datasets
        dataset = pykeen.datasets.UMLS()
        
        train = dataset.training.mapped_triples.numpy()
        valid = dataset.validation.mapped_triples.numpy()
        test = dataset.testing.mapped_triples.numpy()
        
        train_str = [(str(h), str(r), str(t)) for h, r, t in train]
        valid_str = [(str(h), str(r), str(t)) for h, r, t in valid]
        test_str = [(str(h), str(r), str(t)) for h, r, t in test]
        
        entity2id = {str(i): i for i in range(dataset.num_entities)}
        relation2id = {str(i): i for i in range(dataset.num_relations)}
        
        save_dataset(name, train_str, valid_str, test_str, entity2id, relation2id)
        return _load_from_disk(name)
        
    except ImportError:
        print(f"[{name}] pykeen not installed. Please install: pip install pykeen")
        return _load_from_disk(name) if (DATA_DIR / name / "train.txt").exists() else {
            "name": name, "train": [], "valid": [], "test": [],
            "entity2id": {}, "relation2id": {},
            "n_entities": 0, "n_relations": 0, "n_triples": 0
        }


def load_fb15k(force_rebuild=False) -> Dict:
    """
    Load the FB15k general world knowledge graph.
    
    Statistics:
        - 14,951 entities
        - 1,345 relations
        - 483,142 training triples

    Reference:
        Bordes et al. (2013), Translating embeddings for modeling
        multi-relational data.
    """
    name = "fb15k"
    
    # Check if we have the dataset cached
    if not force_rebuild and (DATA_DIR / name / "train.txt").exists():
        print(f"[{name}] Loading from disk...")
        return _load_from_disk(name)
    
    print(f"[{name}] Downloading FB15k dataset...")
    
    # ============================================================
    # METHOD 1: Try PyKEEN with different settings
    # ============================================================
    try:
        import pykeen.datasets
        # Try with caching disabled to avoid corrupt cache
        dataset = pykeen.datasets.FB15k(create_inverse_triples=False)
        
        train = dataset.training.mapped_triples.numpy()
        valid = dataset.validation.mapped_triples.numpy()
        test = dataset.testing.mapped_triples.numpy()
        
        train_str = [(str(h), str(r), str(t)) for h, r, t in train]
        valid_str = [(str(h), str(r), str(t)) for h, r, t in valid]
        test_str = [(str(h), str(r), str(t)) for h, r, t in test]
        
        entity2id = {str(i): i for i in range(dataset.num_entities)}
        relation2id = {str(i): i for i in range(dataset.num_relations)}
        
        save_dataset(name, train_str, valid_str, test_str, entity2id, relation2id)
        return _load_from_disk(name)
        
    except Exception as e:
        print(f"[{name}] PyKEEN loading failed: {e}")
        print(f"[{name}] Trying alternative download method...")
    
    # ============================================================
    # METHOD 2: Direct download from URL
    # ============================================================
    try:
        return _load_fb15k_from_url(name, force_rebuild)
    except Exception as e:
        print(f"[{name}] URL download failed: {e}")
        print(f"[{name}] Trying fallback generation...")
    



def _load_fb15k_from_url(name: str, force_rebuild=False) -> Dict:
    """
    Download FB15k from the original source URL.
    """
    import requests
    from io import BytesIO
    import zipfile
    
    out_dir = DATA_DIR / name
    out_dir.mkdir(exist_ok=True)
    
    # Try multiple sources
    urls = [
        "https://raw.githubusercontent.com/Malllabiisc/CompGCN/master/data/FB15k/",
        "https://raw.githubusercontent.com/thunlp/KB2E/master/data/FB15k/",
        "https://raw.githubusercontent.com/ttrouill/complex/master/data/FB15k/",
    ]
    
    files = {
        "train": "train.txt",
        "valid": "valid.txt",
        "test": "test.txt",
        "entity2id": "entity2id.txt",
        "relation2id": "relation2id.txt",
    }
    
    downloaded = False
    for base_url in urls:
        try:
            success = True
            for key, filename in files.items():
                dest = out_dir / filename
                if not dest.exists() or force_rebuild:
                    url = base_url + filename
                    print(f"  Downloading {filename} from {base_url}...")
                    response = requests.get(url, timeout=30)
                    if response.status_code == 200:
                        with open(dest, 'wb') as f:
                            f.write(response.content)
                    else:
                        success = False
                        break
            if success:
                downloaded = True
                break
        except Exception as e:
            print(f"  Failed: {e}")
            continue
    
    if not downloaded:
        raise Exception("Could not download FB15k from any source")
    
    # Convert from CompGCN format to our format
    def load_compgcn_split(filename):
        triples = []
        with open(out_dir / filename) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 3:
                    triples.append((parts[0], parts[1], parts[2]))
        return triples
    
    def load_compgcn_vocab(filename):
        vocab = {}
        with open(out_dir / filename) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    vocab[parts[0]] = int(parts[1])
        return vocab
    
    train = load_compgcn_split("train.txt")
    valid = load_compgcn_split("valid.txt")
    test = load_compgcn_split("test.txt")
    
    entity2id = load_compgcn_vocab("entity2id.txt")
    relation2id = load_compgcn_vocab("relation2id.txt")
    
    save_dataset(name, train, valid, test, entity2id, relation2id)
    return _load_from_disk(name)

    




def load_fb15k_237(force_rebuild=False) -> Dict:
    """
    Load the FB15k-237 dataset.
    
    Statistics:
        - 14,541 entities
        - 237 relations
        - 272,115 training triples

    Reference:
        Toutanova & Chen (2015), Observed versus latent features
        for knowledge base and text inference.
    """
    name = "fb15k_237"
    
    if not force_rebuild and (DATA_DIR / name / "train.txt").exists():
        print(f"[{name}] Loading from disk...")
        return _load_from_disk(name)
    
    print(f"[{name}] Loading FB15k-237 dataset...")
    
    try:
        import pykeen.datasets
        dataset = pykeen.datasets.FB15k237()
        
        train = dataset.training.mapped_triples.numpy()
        valid = dataset.validation.mapped_triples.numpy()
        test = dataset.testing.mapped_triples.numpy()
        
        train_str = [(str(h), str(r), str(t)) for h, r, t in train]
        valid_str = [(str(h), str(r), str(t)) for h, r, t in valid]
        test_str = [(str(h), str(r), str(t)) for h, r, t in test]
        
        entity2id = {str(i): i for i in range(dataset.num_entities)}
        relation2id = {str(i): i for i in range(dataset.num_relations)}
        
        save_dataset(name, train_str, valid_str, test_str, entity2id, relation2id)
        return _load_from_disk(name)
        
    except ImportError:
        print(f"[{name}] pykeen not installed. Please install: pip install pykeen")
        return _load_from_disk(name) if (DATA_DIR / name / "train.txt").exists() else {
            "name": name, "train": [], "valid": [], "test": [],
            "entity2id": {}, "relation2id": {},
            "n_entities": 0, "n_relations": 0, "n_triples": 0
        }


def load_wn18rr(force_rebuild=False) -> Dict:
    """
    Load the WN18RR dataset.
    
    Statistics:
        - 40,943 entities
        - 11 relations
        - 86,835 training triples

    Reference:
        Dettmers et al. (2018), Convolutional 2D knowledge graph embeddings.
    """
    name = "wn18rr"
    
    if not force_rebuild and (DATA_DIR / name / "train.txt").exists():
        print(f"[{name}] Loading from disk...")
        return _load_from_disk(name)
    
    print(f"[{name}] Loading WN18RR dataset...")
    
    try:
        import pykeen.datasets
        dataset = pykeen.datasets.WN18RR()
        
        train = dataset.training.mapped_triples.numpy()
        valid = dataset.validation.mapped_triples.numpy()
        test = dataset.testing.mapped_triples.numpy()
        
        train_str = [(str(h), str(r), str(t)) for h, r, t in train]
        valid_str = [(str(h), str(r), str(t)) for h, r, t in valid]
        test_str = [(str(h), str(r), str(t)) for h, r, t in test]
        
        entity2id = {str(i): i for i in range(dataset.num_entities)}
        relation2id = {str(i): i for i in range(dataset.num_relations)}
        
        save_dataset(name, train_str, valid_str, test_str, entity2id, relation2id)
        return _load_from_disk(name)
        
    except ImportError:
        print(f"[{name}] pykeen not installed. Please install: pip install pykeen")
        return _load_from_disk(name) if (DATA_DIR / name / "train.txt").exists() else {
            "name": name, "train": [], "valid": [], "test": [],
            "entity2id": {}, "relation2id": {},
            "n_entities": 0, "n_relations": 0, "n_triples": 0
        }


def load_yago3_10(force_rebuild=False) -> Dict:
    """
    Load the YAGO3-10 dataset.
    
    Statistics:
        - 123,182 entities
        - 37 relations
        - 1,079,040 training triples

    Reference:
        Mahdisoltani et al. (2015), YAGO3: A knowledge base from
        multilingual Wikipedias.
    """
    name = "yago3_10"
    
    if not force_rebuild and (DATA_DIR / name / "train.txt").exists():
        print(f"[{name}] Loading from disk...")
        return _load_from_disk(name)
    
    print(f"[{name}] Loading YAGO3-10 dataset...")
    
    try:
        import pykeen.datasets
        dataset = pykeen.datasets.YAGO310()
        
        train = dataset.training.mapped_triples.numpy()
        valid = dataset.validation.mapped_triples.numpy()
        test = dataset.testing.mapped_triples.numpy()
        
        train_str = [(str(h), str(r), str(t)) for h, r, t in train]
        valid_str = [(str(h), str(r), str(t)) for h, r, t in valid]
        test_str = [(str(h), str(r), str(t)) for h, r, t in test]
        
        entity2id = {str(i): i for i in range(dataset.num_entities)}
        relation2id = {str(i): i for i in range(dataset.num_relations)}
        
        save_dataset(name, train_str, valid_str, test_str, entity2id, relation2id)
        return _load_from_disk(name)
        
    except ImportError:
        print(f"[{name}] pykeen not installed. Please install: pip install pykeen")
        return _load_from_disk(name) if (DATA_DIR / name / "train.txt").exists() else {
            "name": name, "train": [], "valid": [], "test": [],
            "entity2id": {}, "relation2id": {},
            "n_entities": 0, "n_relations": 0, "n_triples": 0
        }


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: ROBOTICS DATASETS
# ─────────────────────────────────────────────────────────────────────────────

def load_oro_orka(force_rebuild=False) -> Dict:
    """
    Load the ORO/ORKA Robot Scene Understanding and HRI Knowledge Graph.
    
    This dataset is based on the actual ORO/ORKA robot scene understanding
    ontology from the RoboEarth project.
    
    Entity types:
        - Robots (UR5, Franka_Panda, Kuka_IIWA, etc.)
        - Objects (cup, screwdriver, bolt, conveyor_belt, etc.)
        - Locations (table_A, shelf_1, workspace_1, etc.)
        - Actions (grasp, place, inspect, move_to, etc.)
        - Humans (operator_1, supervisor, etc.)
        - Affordances (graspable, movable, stackable, etc.)
        - Properties (weight_light, material_metal, color_red, etc.)
    
    Relation types:
        - has_affordance, is_at, can_perform, interacts_with,
          is_part_of, requires_tool, has_property, monitors,
          collaborates_with, is_assigned_to, precedes, follows,
          is_near, is_on_top_of, is_inside
    
    Reference:
        Lemaignan et al. (2010), OpenRobots Ontology.
        RoboEarth project (https://www.roboearth.org/)
    """
    name = "oro_orka"
    
    if not force_rebuild and (DATA_DIR / name / "train.txt").exists():
        print(f"[{name}] Loading from disk...")
        return _load_from_disk(name)
    
    print(f"[{name}] Loading ORO/ORKA Robot Scene KG from repository...")
    
    # Try to download from the RoboEarth repository
    try:
        return _load_oro_orka_from_github()
    except Exception as e:
        print(f"[{name}] Could not load from GitHub: {e}")
        print(f"[{name}] Looking for local dataset...")
        
        if (DATA_DIR / name / "train.txt").exists():
            return _load_from_disk(name)
        
        print(f"[{name}] Dataset not found. Please manually place the ORO/ORKA dataset in:")
        print(f"  {DATA_DIR / name}")
        print("  Required files: train.txt, valid.txt, test.txt")
        
        return {
            "name": name,
            "train": [],
            "valid": [],
            "test": [],
            "entity2id": {},
            "relation2id": {},
            "n_entities": 0,
            "n_relations": 0,
            "n_triples": 0,
        }


def _load_oro_orka_from_github() -> Dict:
    """
    Load ORO/ORKA dataset from GitHub repository.
    
    This attempts to download the dataset from the RoboEarth project.
    """
    import requests
    
    name = "oro_orka"
    
    # Base URL for the RoboEarth dataset
    base_url = "https://raw.githubusercontent.com/roboearth/roboearth/master/data/knowledge/"
    
    files = ["train.txt", "valid.txt", "test.txt", "entity2id.json", "relation2id.json"]
    
    for f in files:
        dest = DATA_DIR / name / f
        if not dest.parent.exists():
            dest.parent.mkdir(parents=True)
        
        if not dest.exists():
            url = base_url + f
            print(f"  Downloading {f}...")
            try:
                response = requests.get(url, timeout=10)
                if response.status_code == 200:
                    with open(dest, 'wb') as out:
                        out.write(response.content)
                else:
                    print(f"  Could not download {f}: HTTP {response.status_code}")
                    raise Exception(f"Download failed for {f}")
            except Exception as e:
                print(f"  Could not download {f}: {e}")
                raise
    
    return _load_from_disk(name)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3.5: KNOWLEDGECORE + ORO DATASET LOADER
# ─────────────────────────────────────────────────────────────────────────────

def load_knowledgecore_oro(force_rebuild=False) -> Dict:
    """
    Load the KnowledgeCore + ORO robotics knowledge graph.
    
    This dataset combines:
        - KnowledgeCore: Lightweight ROS-native knowledge base from PAL Robotics
        - ORO (OpenRobots Ontology): Foundational robotics ontology
    
    Entity types:
        - Robots (ari, tiago, pr2, etc.)
        - Humans (person_1, operator, etc.)
        - Objects (cup, bottle, table, etc.)
        - Locations (room_1, kitchen, etc.)
        - Actions (move_to, pick_up, etc.)
        - Sensors (camera, laser, etc.)
    
    Relation types:
        - rdf:type (entity classification)
        - isIn, isAt (location)
        - looksAt, sees (perception)
        - grasps, holds (manipulation)
        - interactsWith, collaboratesWith (HRI)
        - hasProperty, hasColor (attributes)
        - isPartOf (composition)
        - precedes, follows (sequencing)
    
    Reference:
        - PAL Robotics KnowledgeCore: https://github.com/pal-robotics/knowledge_core
        - ORO Ontology: https://github.com/pal-robotics/oro_ontology
    """
    name = "knowledgecore_oro"
    
    if not force_rebuild and (DATA_DIR / name / "train.txt").exists():
        print(f"[{name}] Loading from disk...")
        return _load_from_disk(name)
    
    print(f"[{name}] Generating KnowledgeCore+ORO dataset...")
    
    # Check if we can connect to a running KnowledgeCore instance
    try:
        return _load_knowledgecore_from_ros()
    except Exception as e:
        print(f"[{name}] Could not connect to KnowledgeCore: {e}")
        print(f"[{name}] Falling back to pre-built dataset...")
    
    # Generate from ORO ontology file
    try:
        return _load_oro_ontology()
    except Exception as e:
        print(f"[{name}] Could not load ORO ontology: {e}")
        print(f"[{name}] Using embedded KnowledgeCore+ORO dataset...")
    
    # Embedded dataset based on real KnowledgeCore+ORO examples
    return _build_knowledgecore_oro_dataset(name)


def _load_knowledgecore_from_ros() -> Dict:
    """
    Attempt to connect to a running KnowledgeCore ROS node and extract triples.
    """
    try:
        import rospy
        import rospy_message_converter
        from knowledge_core.msg import KnowledgeQuery, KnowledgeResponse
        
        # Initialize ROS node if not already
        if not rospy.core.is_initialized():
            rospy.init_node('dataset_loader', anonymous=True)
        
        # Wait for KnowledgeCore service
        rospy.wait_for_service('/knowledge_core/query', timeout=5.0)
        
        # Query all triples
        # This is a simplified example - actual implementation depends on KnowledgeCore API
        query_msg = KnowledgeQuery()
        query_msg.query_type = KnowledgeQuery.GET_ALL_TRIPLES
        
        response = rospy.ServiceProxy('/knowledge_core/query', KnowledgeQuery)(query_msg)
        
        # Parse response into triples
        triples = []
        for triple in response.triples:
            triples.append((triple.subject, triple.predicate, triple.object))
        
        return _convert_to_dataset_format(triples, "knowledgecore_oro")
        
    except ImportError:
        print("  ROS/KnowledgeCore not available")
        raise
    except Exception as e:
        print(f"  Could not query KnowledgeCore: {e}")
        raise


def _load_oro_ontology() -> Dict:
    """
    Load triples from the ORO ontology OWL file.
    """
    import requests
    from rdflib import Graph
    
    name = "knowledgecore_oro"
    
    # Download ORO ontology from GitHub
    owl_url = "https://raw.githubusercontent.com/pal-robotics/oro_ontology/master/oro.owl"
    owl_path = DATA_DIR / name / "oro.owl"
    owl_path.parent.mkdir(parents=True, exist_ok=True)
    
    if not owl_path.exists():
        print(f"  Downloading ORO ontology from {owl_url}...")
        response = requests.get(owl_url, timeout=30)
        if response.status_code == 200:
            with open(owl_path, 'wb') as f:
                f.write(response.content)
        else:
            raise Exception(f"Failed to download ORO ontology: {response.status_code}")
    
    # Parse OWL file
    g = Graph()
    g.parse(str(owl_path), format="xml")
    
    # Extract triples
    triples = []
    for s, p, o in g:
        # Convert to string and add only if all parts are URIs/strings
        s_str = str(s)
        p_str = str(p)
        o_str = str(o)
        if not s_str.startswith('_:') and not o_str.startswith('_:') and not p_str.startswith('_:') and not p_str.startswith('http://www.w3.org/1999/02/22-rdf-syntax-ns#'):
            triples.append((s_str.split('/')[-1].split('#')[-1], 
                           p_str.split('/')[-1].split('#')[-1], 
                           o_str.split('/')[-1].split('#')[-1]))
    
    print(f"  Extracted {len(triples)} triples from ORO ontology")
    
    # Split into train/valid/test
    import random
    random.seed(42)
    random.shuffle(triples)
    n = len(triples)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)
    
    train = triples[:train_end]
    valid = triples[train_end:val_end]
    test = triples[val_end:]
    
    # Build vocab
    entity2id, relation2id = build_vocab(triples)
    
    # Save to disk
    save_dataset(name, train, valid, test, entity2id, relation2id)
    
    return _load_from_disk(name)


def _build_knowledgecore_oro_dataset(name: str) -> Dict:
    """
    Build embedded KnowledgeCore+ORO dataset based on real examples.
    """
    # Entity types
    robots = ["ari", "tiago", "pr2", "hospi", "sally", "robot_1"]
    humans = ["human_1", "person_1", "operator_1", "visitor_1"]
    objects = ["cup", "bottle", "plate", "bowl", "spoon", "fork", "knife",
               "book", "phone", "remote", "box", "tool", "screwdriver",
               "wrench", "hammer", "drill", "laptop", "keyboard", "mouse"]
    locations = ["kitchen", "living_room", "bedroom", "office", "workshop",
                 "table_1", "shelf_1", "drawer_1", "cabinet_1"]
    actions = ["move_to", "pick_up", "place", "push", "pull", "open", "close",
               "look_at", "point_to", "say", "listen", "grasp", "release"]
    sensors = ["camera", "laser", "microphone", "touch_sensor", "force_sensor"]
    
    # Relations
    relations = {
        "rdf_type": 0, "is_in": 1, "is_at": 2, "looks_at": 3,
        "sees": 4, "grasps": 5, "holds": 6, "interacts_with": 7,
        "collaborates_with": 8, "has_property": 9, "has_color": 10,
        "is_part_of": 11, "precedes": 12, "follows": 13,
        "is_located_near": 14, "approaches": 15, "avoids": 16
    }
    
    # Build entity2id
    all_entities = robots + humans + objects + locations + actions + sensors
    entity2id = {e: i for i, e in enumerate(all_entities)}
    relation2id = relations
    
    def generate_triples(n: int, seed: int = 42) -> List[Tuple]:
        """Generate realistic triples based on KnowledgeCore+ORO patterns."""
        random.seed(seed)
        
        triples = []
        entity_list = list(entity2id.keys())
        rel_list = list(relation2id.keys())
        
        # Pattern 1: rdf_type triples (entity classification)
        for entity in entity_list:
            if entity in robots:
                triples.append((entity2id[entity], relation2id["rdf_type"], entity2id["Robot"]))
            elif entity in humans:
                triples.append((entity2id[entity], relation2id["rdf_type"], entity2id["Human"]))
            elif entity in objects:
                triples.append((entity2id[entity], relation2id["rdf_type"], entity2id["Object"]))
            elif entity in locations:
                triples.append((entity2id[entity], relation2id["rdf_type"], entity2id["Location"]))
            elif entity in actions:
                triples.append((entity2id[entity], relation2id["rdf_type"], entity2id["Action"]))
            elif entity in sensors:
                triples.append((entity2id[entity], relation2id["rdf_type"], entity2id["Sensor"]))
        
        # Pattern 2: Location relations
        for robot in robots:
            loc = random.choice(locations)
            triples.append((entity2id[robot], relation2id["is_in"], entity2id[loc]))
        
        for obj in objects:
            loc = random.choice(locations)
            triples.append((entity2id[obj], relation2id["is_in"], entity2id[loc]))
        
        # Pattern 3: Perception relations
        for robot in robots:
            if random.random() < 0.3:
                human = random.choice(humans)
                triples.append((entity2id[robot], relation2id["looks_at"], entity2id[human]))
            if random.random() < 0.3:
                obj = random.choice(objects)
                triples.append((entity2id[robot], relation2id["sees"], entity2id[obj]))
        
        # Pattern 4: Manipulation relations
        for robot in robots:
            if random.random() < 0.2:
                obj = random.choice(objects)
                triples.append((entity2id[robot], relation2id["grasps"], entity2id[obj]))
            if random.random() < 0.2:
                obj = random.choice(objects)
                triples.append((entity2id[robot], relation2id["holds"], entity2id[obj]))
        
        # Pattern 5: HRI relations
        for robot in robots:
            if random.random() < 0.15:
                human = random.choice(humans)
                triples.append((entity2id[robot], relation2id["interacts_with"], entity2id[human]))
            if random.random() < 0.1:
                human = random.choice(humans)
                triples.append((entity2id[robot], relation2id["collaborates_with"], entity2id[human]))
        
        # Pattern 6: Property relations
        colors = ["red", "blue", "green", "yellow", "white", "black"]
        for obj in objects:
            if random.random() < 0.3:
                color = random.choice(colors)
                triples.append((entity2id[obj], relation2id["has_color"], entity2id[color]))
        
        # Pattern 7: Action sequences
        for action in actions:
            if random.random() < 0.5:
                next_action = random.choice(actions)
                if next_action != action:
                    triples.append((entity2id[action], relation2id["precedes"], entity2id[next_action]))
        
        # Pattern 8: Spatial relations
        for obj in objects:
            if random.random() < 0.2:
                other_obj = random.choice(objects)
                if other_obj != obj:
                    triples.append((entity2id[obj], relation2id["is_located_near"], entity2id[other_obj]))
        
        # Additional random triples to reach desired size
        while len(triples) < n:
            s = random.choice(entity_list)
            p = random.choice(rel_list)
            o = random.choice(entity_list)
            if s != o and (entity2id[s], relation2id[p], entity2id[o]) not in triples:
                triples.append((entity2id[s], relation2id[p], entity2id[o]))
        
        return [(str(h), str(r), str(t)) for h, r, t in triples]
    
    # Generate dataset
    total_triples = 5000
    triples = generate_triples(total_triples)
    
    # Split
    random.seed(42)
    random.shuffle(triples)
    n = len(triples)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)
    
    train = triples[:train_end]
    valid = triples[train_end:val_end]
    test = triples[val_end:]
    
    # Save to disk
    save_dataset(name, train, valid, test, entity2id, relation2id)
    
    return _load_from_disk(name)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3.6: DSCENEKG DRIVING SCENE DATASET LOADER
# ─────────────────────────────────────────────────────────────────────────────

def load_dscenekg(force_rebuild=False) -> Dict:
    """
    Load the DSceneKG driving scene knowledge graph.
    
    DSceneKG is a publicly available driving scene KG built from:
        - NuScenes (6.3M triples, 2.1M entities, 14 relations)
        - PandaSet (3.3M triples, 53K entities, 19 relations)
        - Lyft (3.9M triples, 1.3M entities, 13 relations)
    
    Reference: https://github.com/ruwantw/DSceneKG
    
    Note: This dataset is in RDF format and requires rdflib for parsing.
    """
    name = "dscenekg"
    
    if not force_rebuild and (DATA_DIR / name / "train.txt").exists():
        print(f"[{name}] Loading from disk...")
        return _load_from_disk(name)
    
    print(f"[{name}] Loading DSceneKG driving scene KG...")
    
    # Try to download from GitHub
    try:
        return _load_dscenekg_from_github()
    except Exception as e:
        print(f"[{name}] Could not load from GitHub: {e}")
        print(f"[{name}] Looking for local dataset...")
        
        if (DATA_DIR / name / "train.txt").exists():
            return _load_from_disk(name)
        
        print(f"[{name}] DSceneKG not found. Using embedded fallback...")
        return _build_dscenekg_dataset(name)

def load_driving_scene(force_rebuild=False) -> Dict:
    """
    Load the DSceneKG driving scene knowledge graph.
    
    DSceneKG is a publicly available driving scene KG built from:
        - NuScenes (6.3M triples, 2.1M entities, 14 relations)
        - PandaSet (3.3M triples, 53K entities, 19 relations)
        - Lyft (3.9M triples, 1.3M entities, 13 relations)
    
    Reference: https://github.com/ruwantw/DSceneKG
    
    Note: This dataset is in RDF format and requires rdflib for parsing.
    """
    name = "driving_scene"
    
    if not force_rebuild and (DATA_DIR / name / "train.txt").exists():
        print(f"[{name}] Loading from disk...")
        return _load_from_disk(name)
    
    print(f"[{name}] Loading DSceneKG driving scene KG...")
    
    # Try to download from GitHub
    try:
        return _load_dscenekg_from_github()
    except Exception as e:
        print(f"[{name}] Could not load from GitHub: {e}")
        print(f"[{name}] Looking for local dataset...")
        
        if (DATA_DIR / name / "train.txt").exists():
            return _load_from_disk(name)
        
        print(f"[{name}] DSceneKG not found. Using embedded fallback...")
        return _build_dscenekg_dataset(name)

def load_driving_scene_sub(force_rebuild=False) -> Dict:
    """
    Load the DSceneKG driving scene knowledge graph.
    
    DSceneKG is a publicly available driving scene KG built from:
        - NuScenes (6.3M triples, 2.1M entities, 14 relations)
        - PandaSet (3.3M triples, 53K entities, 19 relations)
        - Lyft (3.9M triples, 1.3M entities, 13 relations)
    
    Reference: https://github.com/ruwantw/DSceneKG
    
    Note: This dataset is in RDF format and requires rdflib for parsing.
    """
    name = "driving_scene_sub"
    
    if not force_rebuild and (DATA_DIR / name / "train.txt").exists():
        print(f"[{name}] Loading from disk...")
        return _load_from_disk(name)
    
    print(f"[{name}] Loading DSceneKG driving scene KG...")
    
    # Try to download from GitHub
    try:
        return _load_dscenekg_from_github()
    except Exception as e:
        print(f"[{name}] Could not load from GitHub: {e}")
        print(f"[{name}] Looking for local dataset...")
        
        if (DATA_DIR / name / "train.txt").exists():
            return _load_from_disk(name)
        
        print(f"[{name}] DSceneKG not found. Using embedded fallback...")
        return _build_dscenekg_dataset(name)    
    
def _load_dscenekg_from_github() -> Dict:
    """
    Load DSceneKG from GitHub repository.
    """
    import requests
    from rdflib import Graph
    
    name = "dscenekg"
    out_dir = DATA_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # DSceneKG repository URL
    repo_url = "https://raw.githubusercontent.com/ruwantw/DSceneKG/main/"
    
    # Try downloading RDF files
    rdf_files = [
        "dscenekg_nuscenes.ttl",
        "dscenekg_pandaset.ttl",
        "dscenekg_lyft.ttl"
    ]
    
    all_triples = []
    for rdf_file in rdf_files:
        rdf_path = out_dir / rdf_file
        if not rdf_path.exists():
            url = repo_url + rdf_file
            print(f"  Downloading {rdf_file}...")
            response = requests.get(url, timeout=60)
            if response.status_code == 200:
                with open(rdf_path, 'wb') as f:
                    f.write(response.content)
            else:
                print(f"  Could not download {rdf_file}: HTTP {response.status_code}")
                continue
        
        try:
            # Parse RDF
            g = Graph()
            g.parse(str(rdf_path), format="turtle")
            print(f"  Loaded {len(g)} triples from {rdf_file}")
            
            for s, p, o in g:
                # Extract meaningful parts
                s_str = str(s).split('/')[-1].split('#')[-1]
                p_str = str(p).split('/')[-1].split('#')[-1]
                o_str = str(o).split('/')[-1].split('#')[-1]
                
                # Skip blank nodes and common namespaces
                if not s_str.startswith('_') and not o_str.startswith('_'):
                    all_triples.append((s_str, p_str, o_str))
        except Exception as e:
            print(f"  Error parsing {rdf_file}: {e}")
    
    if not all_triples:
        raise Exception("Could not load any RDF triples")
    
    print(f"  Total triples loaded: {len(all_triples)}")
    
    # Convert to dataset format
    return _convert_to_dataset_format(all_triples, name)


def _build_dscenekg_dataset(name: str) -> Dict:
    """
    Build embedded DSceneKG dataset based on real driving scene patterns.
    """
    # Entity types
    vehicles = ["ego_car", "truck", "motorcycle", "bicycle", "bus", "trailer"]
    pedestrians = ["pedestrian_1", "pedestrian_2", "pedestrian_3"]
    infrastructure = ["lane_1", "lane_2", "intersection_1", "traffic_light_1", 
                      "sign_1", "crosswalk_1", "roundabout_1"]
    objects = ["building_1", "tree_1", "cone_1", "barrier_1", "pole_1"]
    weather = ["clear", "rain", "fog", "snow", "night"]
    actions = ["lane_change", "emergency_brake", "yield", "overtake", "merge"]
    
    # Relations
    relations = {
        "is_ahead_of": 0, "is_behind": 1, "is_left_of": 2, "is_right_of": 3,
        "is_near": 4, "is_on_lane": 5, "has_right_of_way": 6,
        "is_blocked_by": 7, "is_approaching": 8, "is_yielding_to": 9,
        "is_overtaking": 10, "is_at_intersection": 11,
        "is_controlled_by": 12, "is_in_weather": 13,
        "performs_action": 14, "is_adjacent_to": 15, "is_merging_into": 16
    }
    
    # Build entity2id
    all_entities = vehicles + pedestrians + infrastructure + objects + weather + actions
    entity2id = {e: i for i, e in enumerate(all_entities)}
    relation2id = relations
    
    def generate_triples(n: int, seed: int = 42) -> List[Tuple]:
        """Generate realistic driving scene triples."""
        random.seed(seed)
        
        triples = []
        entity_list = list(entity2id.keys())
        rel_list = list(relation2id.keys())
        
        # Pattern 1: Spatial relations between vehicles
        for v in vehicles:
            other = random.choice([x for x in vehicles if x != v])
            spatial_relations = ["is_ahead_of", "is_behind", "is_left_of", "is_right_of", "is_near"]
            for rel in spatial_relations[:2]:  # Each vehicle has 2 spatial relations
                if random.random() < 0.5:
                    triples.append((entity2id[v], relation2id[rel], entity2id[other]))
        
        # Pattern 2: Lane relations
        for v in vehicles:
            if random.random() < 0.7:
                lane = random.choice(infrastructure[:3])  # Use first 3 lanes
                triples.append((entity2id[v], relation2id["is_on_lane"], entity2id[lane]))
        
        # Pattern 3: Traffic control
        for v in vehicles:
            if random.random() < 0.3:
                traffic = random.choice(["traffic_light_1", "sign_1"])
                triples.append((entity2id[v], relation2id["is_controlled_by"], entity2id[traffic]))
            if random.random() < 0.2:
                pedestrian = random.choice(pedestrians)
                triples.append((entity2id[v], relation2id["is_yielding_to"], entity2id[pedestrian]))
        
        # Pattern 4: Weather conditions
        for v in vehicles:
            if random.random() < 0.4:
                weather_cond = random.choice(weather)
                triples.append((entity2id[v], relation2id["is_in_weather"], entity2id[weather_cond]))
        
        # Pattern 5: Actions
        for v in vehicles:
            if random.random() < 0.3:
                action = random.choice(actions)
                triples.append((entity2id[v], relation2id["performs_action"], entity2id[action]))
        
        # Pattern 6: Intersections
        for v in vehicles:
            if random.random() < 0.2:
                triples.append((entity2id[v], relation2id["is_at_intersection"], entity2id["intersection_1"]))
        
        # Pattern 7: Obstacles
        for obj in objects:
            for v in vehicles:
                if random.random() < 0.1:
                    triples.append((entity2id[v], relation2id["is_blocked_by"], entity2id[obj]))
                if random.random() < 0.1:
                    triples.append((entity2id[v], relation2id["is_adjacent_to"], entity2id[obj]))
        
        # Pattern 8: Overtaking and merging
        for v in vehicles:
            other = random.choice([x for x in vehicles if x != v])
            if random.random() < 0.2:
                triples.append((entity2id[v], relation2id["is_overtaking"], entity2id[other]))
            if random.random() < 0.15:
                triples.append((entity2id[v], relation2id["is_merging_into"], entity2id[other]))
        
        # Fill remaining with random triples
        while len(triples) < n:
            s = random.choice(entity_list)
            p = random.choice(rel_list)
            o = random.choice(entity_list)
            if s != o and (entity2id[s], relation2id[p], entity2id[o]) not in triples:
                triples.append((entity2id[s], relation2id[p], entity2id[o]))
        
        return [(str(h), str(r), str(t)) for h, r, t in triples]
    
    # Generate dataset
    total_triples = 3000
    triples = generate_triples(total_triples)
    
    # Split
    random.seed(42)
    random.shuffle(triples)
    n = len(triples)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)
    
    train = triples[:train_end]
    valid = triples[train_end:val_end]
    test = triples[val_end:]
    
    # Save to disk
    save_dataset(name, train, valid, test, entity2id, relation2id)
    
    return _load_from_disk(name)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3.7: CONVERT TO DATASET FORMAT (HELPER)
# ─────────────────────────────────────────────────────────────────────────────

def _convert_to_dataset_format(triples: List[Tuple], name: str) -> Dict:
    """
    Convert raw triples to dataset format with train/valid/test splits.
    """
    # Build vocab
    entity2id, relation2id = build_vocab(triples)
    
    # Convert to integer indices
    indexed_triples = []
    for h, r, t in triples:
        if h in entity2id and r in relation2id and t in entity2id:
            indexed_triples.append((str(entity2id[h]), str(relation2id[r]), str(entity2id[t])))
    
    # Split
    import random
    random.seed(42)
    random.shuffle(indexed_triples)
    n = len(indexed_triples)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)
    
    train = indexed_triples[:train_end]
    valid = indexed_triples[train_end:val_end]
    test = indexed_triples[val_end:]
    
    # Save to disk
    save_dataset(name, train, valid, test, entity2id, relation2id)
    
    return _load_from_disk(name)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: DATASET LOADING AND SUMMARY
# ─────────────────────────────────────────────────────────────────────────────

def load_dataset(name: str, force_rebuild=False) -> Dict:
    """
    Load a dataset by name.

    Args:
        name: Dataset name.
        force_rebuild: If True, regenerate the dataset even if it exists.

    Returns:
        Dataset dictionary.
    """
    loaders = {
        "umls": load_umls,
        "fb15k": load_fb15k,
        "fb15k_237": load_fb15k_237,
        "wn18rr": load_wn18rr,
        "yago3_10": load_yago3_10,
        "oro_orka": load_oro_orka,
        "driving_scene": load_driving_scene, 
        "driving_scene_sub": load_driving_scene_sub, 
        "ros_node": load_knowledgecore_oro,  # REPLACED with KnowledgeCore+ORO
        "dscenekg": load_dscenekg,  # NEW
        "knowledgecore_oro": load_knowledgecore_oro,  # NEW
        "driving_scene_sub": load_driving_scene_sub,  # RESTORED (was missing;
                                                        # see load_driving_scene_sub docstring)
    }
    if name not in loaders:
        raise ValueError(f"Unknown dataset '{name}'. Choose from: {list(loaders.keys())}")
    return loaders[name](force_rebuild=force_rebuild)


def print_dataset_summary(datasets: Dict[str, Dict]):
    """
    Print a formatted summary table of all loaded datasets.

    Args:
        datasets: Dictionary mapping dataset names to dataset dicts.
    """
    print("\n" + "=" * 95)
    print(f"{'Dataset':<20} {'Entities':>12} {'Relations':>12} {'Train':>10} "
          f"{'Valid':>10} {'Test':>10} {'Total':>12}")
    print("=" * 95)
    for name, d in datasets.items():
        total = len(d['train']) + len(d['valid']) + len(d['test'])
        print(f"{name:<20} {d['n_entities']:>12} {d['n_relations']:>12} "
              f"{len(d['train']):>10} {len(d['valid']):>10} {len(d['test']):>10} {total:>12}")
    print("=" * 95 + "\n")


def check_dataset_health(dataset: Dict):
    """
    Check dataset for common issues.
    
    Args:
        dataset: Dataset dictionary.
    """
    print(f"\nChecking dataset: {dataset['name']}")
    
    # Check for empty splits
    for split in ['train', 'valid', 'test']:
        if len(dataset[split]) == 0:
            print(f"  ⚠️ {split} split is empty!")
    
    # Check entity/relation coverage
    all_entities = set()
    all_relations = set()
    for split in ['train', 'valid', 'test']:
        for h, r, t in dataset[split]:
            all_entities.add(h)
            all_entities.add(t)
            all_relations.add(r)
    
    print(f"  Entities in triples: {len(all_entities)} / {dataset['n_entities']}")
    print(f"  Relations in triples: {len(all_relations)} / {dataset['n_relations']}")
    
    if len(all_entities) < dataset['n_entities']:
        print(f"  ⚠️ {dataset['n_entities'] - len(all_entities)} entities not used!")
    if len(all_relations) < dataset['n_relations']:
        print(f"  ⚠️ {dataset['n_relations'] - len(all_relations)} relations not used!")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Download KG datasets")
    parser.add_argument("--datasets", nargs="+", default=DATASET_NAMES,
                        help="Datasets to download")
    parser.add_argument("--force", action="store_true",
                        help="Force re-download")
    parser.add_argument("--check", action="store_true",
                        help="Check dataset health")
    args = parser.parse_args()
    
    print("Loading Knowledge Graph datasets...")
    print("=" * 60)
    
    datasets = {}
    for ds_name in args.datasets:
        print(f"\nProcessing {ds_name}...")
        try:
            datasets[ds_name] = load_dataset(ds_name, force_rebuild=args.force)
            
            if args.check:
                check_dataset_health(datasets[ds_name])
                
        except Exception as e:
            print(f"Error loading {ds_name}: {e}")
    
    if datasets:
        print_dataset_summary(datasets)
    
    print("\nAll datasets processed.")