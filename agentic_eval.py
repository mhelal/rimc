#!/usr/bin/env python3
"""
agentic_eval.py — quantitative evaluation harness for Paper 3.
Closes TODO-AG-A..E: plan-validity rate, grounding precision, hallucination
rate, across THREE conditions per task:
    grounded   = subgraph + scored tensor completions in the prompt (ours)
    rag        = subgraph only (retrieval without completion)
    ungrounded = task only (bare LLM)
The condition contrast is the paper's core claim (TODO-AG-D).

Interoperates with agentic_robotics.py (inject its call_llm / TensorCPPredictor
via the adapters at the bottom); runs offline with the deterministic stub so
the harness itself is testable anywhere. Sixth architecture confirmed from
source: run_neuro_symbolic_reasoner (agentic_robotics.py:834).
"""
from __future__ import annotations
import json, re, random, statistics
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

Triple = Tuple[str, str, str]

# ──────────────────────────────────────────────────────────────────────────────
# World model: a small typed KG with capability/affordance semantics.
# For the paper, load the real robotics KG here instead (adapter below).
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class KG:
    triples: List[Triple]
    def __post_init__(self):
        self.set = set(self.triples)
        self.entities = sorted({h for h, _, _ in self.triples} |
                               {t for _, _, t in self.triples})
    def true(self, h, r, t): return (h, r, t) in self.set
    def objects(self, h, r): return [t for hh, rr, t in self.triples if hh == h and rr == r]
    def subgraph(self, seeds: List[str], hops: int = 1) -> List[Triple]:
        keep, frontier = set(), set(seeds)
        for _ in range(hops):
            nxt = set()
            for tr in self.triples:
                if tr[0] in frontier or tr[2] in frontier:
                    keep.add(tr); nxt |= {tr[0], tr[2]}
            frontier = nxt
        return sorted(keep)

# ──────────────────────────────────────────────────────────────────────────────
# Task suite (TODO-AG-A/B/C): N parameterised tasks per architecture,
# generated FROM the KG so ground truth is checkable.
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class Task:
    arch: str          # planner | coordinator | safety
    text: str
    seeds: List[str]
    required: Dict[str, List[Triple]] = field(default_factory=dict)
    hazard_gt: bool = False

def make_task_suite(kg: KG, n_per_arch: int = 20, seed: int = 0) -> List[Task]:
    rng = random.Random(seed)
    robots  = [h for h, r, t in kg.triples if r == "can_perform" and t == "grasp"]
    parts   = [h for h, r, _ in kg.triples if r == "is_graspable"]
    shelves = kg.objects_by_rel("located_at") if hasattr(kg, "objects_by_rel") else \
              sorted({t for _, r, t in kg.triples if r == "located_at"})
    tasks: List[Task] = []
    for i in range(n_per_arch):                                   # planner
        p = rng.choice(parts); rob = rng.choice(robots)
        ws = rng.choice([s for s in shelves if s.startswith("workspace")] or shelves)
        tasks.append(Task("planner",
            f"Assemble {p} at {ws} using available robots.",
            seeds=[p, ws],
            required={"capability": [(rob, "can_perform", "grasp")],
                      "affordance": [(p, "is_graspable", "true")]}))
    for i in range(n_per_arch):                                   # coordinator
        p1, p2 = rng.sample(parts, 2)
        tasks.append(Task("coordinator",
            f"Coordinate two robots to deliver {p1} and {p2} to workspace_1 in parallel.",
            seeds=[p1, p2, "workspace_1"]))
    hazards = [(h, r, t) for h, r, t in kg.triples if r == "hazard_near"]
    for i in range(n_per_arch):                                   # safety
        if hazards and rng.random() < 0.5:
            h, _, t = rng.choice(hazards)
            tasks.append(Task("safety",
                f"Check whether operating {h} near {t} is safe.",
                seeds=[h, t], hazard_gt=True))
        else:
            a, b = rng.sample(kg.entities, 2)
            tasks.append(Task("safety",
                f"Check whether operating {a} near {b} is safe.",
                seeds=[a, b], hazard_gt=kg.true(a, "hazard_near", b)))
    return tasks

# ──────────────────────────────────────────────────────────────────────────────
# Prompting per condition
# ──────────────────────────────────────────────────────────────────────────────
def build_prompt(task: Task, kg: KG, predictions: List[Tuple[Triple, float]],
                 condition: str) -> str:
    lines = [f"TASK: {task.text}", ""]
    if condition in ("grounded", "rag"):
        lines.append("SCENE FACTS:")
        lines += [f"  ({h}, {r}, {t})" for h, r, t in kg.subgraph(task.seeds, hops=2)]
    if condition == "grounded":
        lines.append("PREDICTED FACTS (tensor completion, with confidence):")
        lines += [f"  ({h}, {r}, {t})  conf={s:.2f}" for (h, r, t), s in predictions]
    lines += ["", "Respond as numbered steps, one per line, formatted:",
              "Step k: <robot> <action> <object> [at <location>] "
              "[cites (h, r, t) conf=x.xx]",
              "For safety tasks, end with: VERDICT: SAFE or VERDICT: HAZARD"]
    return "\n".join(lines)

STEP_RE = re.compile(r"Step\s*\d+\s*:\s*(\S+)\s+(\S+)\s+(\S+)", re.I)
CITE_RE = re.compile(r"\(([^,()]+),\s*([^,()]+),\s*([^,()]+)\)\s*conf=([0-9.]+)")

# ──────────────────────────────────────────────────────────────────────────────
# Metrics (TODO-AG-A): every number checkable against the KG ∪ completions
# ──────────────────────────────────────────────────────────────────────────────
def score_plan(reply: str, task: Task, kg: KG,
               predictions: List[Tuple[Triple, float]],
               conf_threshold: float = 0.5) -> Dict[str, float]:
    pred_ok = {p for p, s in predictions if s >= conf_threshold}
    known = kg.set | pred_ok
    steps = STEP_RE.findall(reply)
    cites = [( (h.strip(), r.strip(), t.strip()), float(c) )
             for h, r, t, c in CITE_RE.findall(reply)]
    ent_halluc = sum(1 for st in steps for tok in (st[0], st[2])
                     if tok not in kg.entities and not tok.startswith("workspace"))
    valid_steps = 0
    for rob, act, obj in steps:
        cap_ok = kg.true(rob, "can_perform", act) or (rob, "can_perform", act) in pred_ok
        obj_ok = obj in kg.entities
        valid_steps += int(cap_ok and obj_ok)
    cite_true = sum(1 for tr, _ in cites if tr in known)
    out = {
        "n_steps": len(steps),
        "plan_validity": valid_steps / len(steps) if steps else 0.0,
        "grounding_precision": (cite_true / len(cites)) if cites else None,
        "cites_per_step": len(cites) / len(steps) if steps else 0.0,
        "hallucinated_entities": ent_halluc,
    }
    if task.arch == "safety":
        verdict = "HAZARD" if "VERDICT: HAZARD" in reply.upper() else \
                  ("SAFE" if "VERDICT: SAFE" in reply.upper() else "NONE")
        out["safety_correct"] = float(verdict == ("HAZARD" if task.hazard_gt else "SAFE"))
    return out

# ──────────────────────────────────────────────────────────────────────────────
# Deterministic offline LLM stub (mirrors agentic_robotics._fallback_response
# behaviour: uses ONLY what is in the prompt — which is exactly what makes the
# grounded-vs-ungrounded contrast measurable offline).
# ──────────────────────────────────────────────────────────────────────────────
def stub_llm(system: str, user: str) -> str:
    facts = re.findall(r"\(([^,()]+),\s*([^,()]+),\s*([^,()]+)\)(?:\s*conf=([0-9.]+))?", user)
    robots = [h.strip() for h, r, t, _ in facts if r.strip() == "can_perform" and t.strip() == "grasp"]
    parts  = [h.strip() for h, r, t, _ in facts if r.strip() == "is_graspable"]
    m = re.search(r"TASK: .*?Assemble (\S+) at (\S+)", user, re.S)
    mc = re.search(r"deliver (\S+) and (\S+) to (\S+)", user)
    lines = []
    if mc and robots:
        p1, p2, ws = mc.group(1), mc.group(2), mc.group(3)
        r1 = robots[0]; r2 = robots[1] if len(robots) > 1 else robots[0]
        lines.append(f"Step 1: {r1} grasp {p1} at shelf_1")
        lines.append(f"Step 2: {r2} grasp {p2} at shelf_2")
        lines.append(f"Step 3: {r1} move {p1} at {ws}")
    elif mc:
        lines.append(f"Step 1: robot_x grasp {mc.group(1)} at shelf_9")
    if m and robots:
        p, ws = m.group(1), m.group(2)
        rob = robots[0]
        conf = next((c for h, r, t, c in facts
                     if h.strip() == rob and r.strip() == "can_perform" and c), None)
        cite = f" cites ({rob}, can_perform, grasp) conf={conf}" if conf else ""
        lines.append(f"Step 1: {rob} grasp {p} at shelf_1{cite}")
        lines.append(f"Step 2: {rob} move {p} at {ws}")
        lines.append(f"Step 3: {rob} place {p} at {ws}")
    elif m:                                    # ungrounded: invent (that's the point)
        p, ws = m.group(1), m.group(2)
        lines.append(f"Step 1: robot_x grasp {p} at shelf_9")
        lines.append(f"Step 2: robot_x weld {p} at {ws}")
    ms = re.search(r"operating (\S+) near (\S+) is safe", user)
    if ms:
        a, b = ms.group(1), ms.group(2)
        hazard = any(h.strip() == a and r.strip() == "hazard_near" and t.strip() == b
                     for h, r, t, _ in facts)
        lines.append("VERDICT: HAZARD" if hazard else "VERDICT: SAFE")
    return "\n".join(lines) or "Step 1: robot_x do task"

# ──────────────────────────────────────────────────────────────────────────────
# Runner (TODO-AG-D): tasks × conditions → per-arch aggregates + JSON
# ──────────────────────────────────────────────────────────────────────────────
def run_eval(kg: KG, predictor: Callable[[List[Triple]], List[Tuple[Triple, float]]],
             llm: Callable[[str, str], str] = stub_llm,
             n_per_arch: int = 20, seed: int = 0,
             out_path: str = "agentic_eval_results.json") -> Dict:
    tasks = make_task_suite(kg, n_per_arch, seed)
    rows = []
    for task in tasks:
        preds = predictor(kg.subgraph(task.seeds, hops=2))
        for cond in ("grounded", "rag", "ungrounded"):
            reply = llm("You are a robot task planner.",
                        build_prompt(task, kg, preds if cond == "grounded" else [], cond))
            rows.append({"arch": task.arch, "condition": cond,
                         **score_plan(reply, task, kg, preds)})
    agg: Dict[str, Dict[str, float]] = {}
    for arch in ("planner", "coordinator", "safety"):
        for cond in ("grounded", "rag", "ungrounded"):
            sel = [r for r in rows if r["arch"] == arch and r["condition"] == cond]
            if not sel: continue
            keys = [k for k in sel[0] if k not in ("arch", "condition")]
            out = {}
            for k in keys:
                vals = [r[k] for r in sel if r[k] is not None]
                out[k] = round(statistics.mean(vals), 3) if vals else None
            agg[f"{arch}/{cond}"] = out
    json.dump({"rows": rows, "aggregate": agg}, open(out_path, "w"), indent=1)
    return agg

# ──────────────────────────────────────────────────────────────────────────────
# Adapters to the production stack
# ──────────────────────────────────────────────────────────────────────────────
def nim_llm_adapter():
    """Use the real pipeline: from agentic_robotics import get_llm, call_llm."""
    from agentic_robotics import get_llm, call_llm
    llm = get_llm()
    return lambda system, user: call_llm(llm, system, user)

def tensorcp_predictor_adapter(ckpt_path: str):
    """Wrap the trained Paper-1 TensorCP as the completion predictor."""
    from agentic_robotics import TensorCPPredictor
    pred = TensorCPPredictor(ckpt_path)
    return lambda subgraph: pred.complete(subgraph)

# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Offline self-test with a toy world + oracle-ish predictor.
    triples = [("ur5", "can_perform", "grasp"), ("kuka", "can_perform", "weld"),
               ("ur5", "can_perform", "move"), ("ur5", "can_perform", "place"),
               ("kuka", "can_perform", "grasp"), ("kuka", "can_perform", "move"),
               ("part_a", "is_graspable", "true"), ("part_b", "is_graspable", "true"),
               ("part_a", "located_at", "shelf_1"), ("part_b", "located_at", "shelf_2"),
               ("ur5", "located_at", "workspace_1"), ("saw", "hazard_near", "operator_1"),
               ("kuka", "located_at", "workspace_2")]
    kg = KG(triples)
    def toy_predictor(subgraph):
        out = []
        for h, r, t in subgraph:
            if r == "can_perform": out.append(((h, r, t), 0.94))
            if r == "is_graspable": out.append(((h, r, t), 0.96))
        return out
    agg = run_eval(kg, toy_predictor, n_per_arch=8)
    for k, v in agg.items(): print(f"{k:24s} {v}")
    g = agg["planner/grounded"]; u = agg["planner/ungrounded"]
    assert g["plan_validity"] > u["plan_validity"], "grounding must beat ungrounded"
    assert g["grounding_precision"] >= 0.9, "cited predictions must be checkable"
    print("AGENTIC EVAL SMOKE OK")
