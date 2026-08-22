"""
robotics_data_prep.py — convert REAL robotics knowledge graphs (ORO, KnowledgeCore,
DSceneKG) from their published RDF/OWL/TTL form into the tab-separated triple
format the RIMC pipeline expects, with entity2id / relation2id vocabularies.

NO SYNTHETIC DATA. Every triple comes from the real published source files.
This script only parses and reformats; it never invents facts. If a source file
is missing, it errors and tells you exactly where to get it.

Output for each dataset <name> goes to data/<name>/:
    train.txt  valid.txt  test.txt   (tab-separated: head <TAB> relation <TAB> tail)
    entity2id.json  relation2id.json

Requires: pip install rdflib   (only for the RDF-parsing step)

────────────────────────────────────────────────────────────────────────────
WHERE TO GET THE REAL SOURCE FILES (all public, all real):

  oro_orka  (OpenRobots Ontology, Lemaignan et al., LAAS-CNRS / IROS 2010)
    - OWL ontology. Options:
        git clone http://trac.laas.fr/git/robots/oro.git   -> *.owl
        or snapshot: https://www.laas.fr/~slemaign/oro/oro-20100112.tar.gz
        or PAL Robotics distribution: /opt/pal/.../share/oro/ontologies/*.owl
      Place the .owl file at:  raw_robotics/oro/oro.owl

  knowledgecore_oro  (KnowledgeCore, PAL Robotics)
    - RDFlib-backed KB; ships an OWL ontology.
        git clone https://github.com/severin-lemaignan/knowledge_core
      Use the bundled ontology (e.g. ontologies/*.owl in the repo), place at:
        raw_robotics/knowledgecore/kb.owl
      (KnowledgeCore stores facts as (subject, predicate, object), e.g.
       "ari rdf:type Robot" — a native triple store.)

  dscenekg  (DSceneKG, Wickramarachchi et al., Bosch + USC, ISWC 2024)
    - Turtle (.ttl) from real Pandaset/NuScenes driving scenes:
        DSceneKG-Pandaset.ttl:
          https://drive.google.com/file/d/15pI4J3WYeoD4uBsbtUNIh51eegVThOAe/view
        commonsense-enhanced version (direct GitHub, easiest):
          https://github.com/boschresearch/ad_cskg/blob/main/pandaset_ad_csk.ttl
      Place the .ttl at:  raw_robotics/dscenekg/dscenekg.ttl
      (driving_scene aliases dscenekg — same file.)
────────────────────────────────────────────────────────────────────────────
"""

import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw_robotics"
DATA_DIR = HERE / "data"

# Predicates that carry no graph structure for link prediction (schema noise).
# We keep rdf:type (it is a real, useful relation in these KGs) but drop pure
# annotation/label predicates that would only inflate the relation vocabulary.
SKIP_PREDICATES = {
    "http://www.w3.org/2000/01/rdf-schema#label",
    "http://www.w3.org/2000/01/rdf-schema#comment",
    "http://www.w3.org/2002/07/owl#versionInfo",
    "http://www.w3.org/2000/01/rdf-schema#seeAlso",
    "http://www.w3.org/2000/01/rdf-schema#isDefinedBy",
}


def _localname(uri: str) -> str:
    """Turn a URI/IRI into a compact readable name: last path/# segment."""
    s = str(uri)
    if "#" in s:
        s = s.rsplit("#", 1)[1]
    elif "/" in s:
        s = s.rsplit("/", 1)[1]
    return s.strip()


def rdf_to_triples(src_file: Path, keep_literals: bool = False):
    """Parse an RDF file (any rdflib-supported format) into (h, r, t) name triples.

    Only real asserted statements are emitted. Literal objects are dropped by
    default (link prediction is over entities, not string/number literals).
    """
    from rdflib import Graph, URIRef, BNode  # local import: only needed here

    g = Graph()
    # rdflib guesses the format from the extension (.owl/.ttl/.nt/.rdf).
    g.parse(str(src_file))

    triples = []
    for s, p, o in g:
        if str(p) in SKIP_PREDICATES:
            continue
        # subject must be a named/blank node
        if isinstance(o, (URIRef, BNode)) or keep_literals:
            h = _localname(s)
            r = _localname(p)
            t = _localname(o)
            if h and r and t:
                triples.append((h, r, t))
    # de-duplicate, keep deterministic order
    seen, out = set(), []
    for tr in triples:
        if tr not in seen:
            seen.add(tr)
            out.append(tr)
    return out


def build_vocab(triples):
    ents, rels = set(), set()
    for h, r, t in triples:
        ents.add(h); ents.add(t); rels.add(r)
    entity2id = {e: i for i, e in enumerate(sorted(ents))}
    relation2id = {r: i for i, r in enumerate(sorted(rels))}
    return entity2id, relation2id


def split_and_save(name: str, triples, seed: int = 42):
    """Split into train/valid/test and save in the pipeline's format.

    Split is on the real triples; we save NAME-based triples (matching the
    name->id vocab) so they round-trip correctly through the loader.
    """
    if len(triples) < 10:
        raise ValueError(
            f"[{name}] only {len(triples)} triples parsed — source file looks "
            f"empty or wrong. Check the file at the path printed above.")

    entity2id, relation2id = build_vocab(triples)
    random.seed(seed)
    shuffled = triples[:]
    random.shuffle(shuffled)
    n = len(shuffled)
    a, b = int(n * 0.8), int(n * 0.9)
    train, valid, test = shuffled[:a], shuffled[a:b], shuffled[b:]

    out = DATA_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    for split_name, split in [("train", train), ("valid", valid), ("test", test)]:
        with open(out / f"{split_name}.txt", "w") as f:
            for h, r, t in split:
                f.write(f"{h}\t{r}\t{t}\n")
    with open(out / "entity2id.json", "w") as f:
        json.dump(entity2id, f, indent=2)
    with open(out / "relation2id.json", "w") as f:
        json.dump(relation2id, f, indent=2)

    print(f"[{name}] {len(triples)} real triples | {len(entity2id)} entities | "
          f"{len(relation2id)} relations | "
          f"split {len(train)}/{len(valid)}/{len(test)}")


SOURCES = {
    "oro_orka":          RAW / "oro" / "oro.owl",
    "knowledgecore_oro": RAW / "knowledgecore" / "kb.owl",
    "dscenekg":          RAW / "dscenekg" / "dscenekg.ttl",
}


def prepare(name: str):
    src = SOURCES[name]
    if not src.exists():
        raise FileNotFoundError(
            f"[{name}] real source file not found at {src}.\n"
            f"    See the header of robotics_data_prep.py for the exact public "
            f"download link, place the file there, and re-run.")
    print(f"[{name}] parsing real source: {src}")
    triples = rdf_to_triples(src)
    split_and_save(name, triples)


if __name__ == "__main__":
    import sys
    targets = sys.argv[1:] or list(SOURCES.keys())
    missing = []
    for name in targets:
        try:
            prepare(name)
        except FileNotFoundError as e:
            print(e)
            missing.append(name)
    # driving_scene is an alias of dscenekg — copy the prepared files across.
    if "dscenekg" in targets and (DATA_DIR / "dscenekg" / "train.txt").exists():
        import shutil
        dst = DATA_DIR / "driving_scene"
        dst.mkdir(parents=True, exist_ok=True)
        for f in ["train.txt", "valid.txt", "test.txt",
                  "entity2id.json", "relation2id.json"]:
            shutil.copy(DATA_DIR / "dscenekg" / f, dst / f)
        print("[driving_scene] aliased from dscenekg (same real KG)")
    if missing:
        print(f"\nMissing real sources for: {missing}. "
              f"Download them (links in this file's header) and re-run.")
