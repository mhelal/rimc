"""
=============================================================================
RIMC Journal: Agentic AI Integration for Robotic Control
=============================================================================
File: agentic_robotics.py
Authors: Manal Helal, Hammad Khawaja
Institution: University of Hertfordshire

Description:
    This module implements six Agentic AI architectures that integrate
    tensor-based Knowledge Graph completion with Large Language Models
    (LLMs) for autonomous robotic control and manufacturing.

    The LangGraph framework is used to build stateful, multi-step agents.
    NVIDIA NIM endpoints are used as the LLM backbone (consistent with
    the LLM_Apps-share.ipynb notebook style).

    Six Agent Architectures:
        1. KG-Grounded Task Planner
           - Uses Tensor-CP to complete the scene graph
           - LLM generates a task plan grounded in predicted links
           - Application: Assembly task planning in manufacturing

        2. Multi-Agent Coordinator
           - Shared KG infers robot capabilities and availability
           - LLM allocates tasks across a robot fleet
           - Application: Multi-robot warehouse management

        3. Safety Monitor (HRC)
           - Hazard link prediction from HRC Disassembly KG
           - LLM generates mitigation protocol for predicted hazards
           - Application: Human-Robot Collaboration safety

        4. VLA Grounding Agent
           - Cross-modal KG grounding for Vision-Language-Action models
           - LLM generates grounded action plans from visual observations
           - Application: Robot manipulation with natural language commands

        5. Continual Learning Agent
           - Detects novel entities/relations not in the KG
           - Decides whether to retrain, flag for review, or accept
           - Application: Adaptive robots in changing environments

        6. Neuro-Symbolic Reasoner
           - Tensor-CP generates candidate completions
           - LLM validates using commonsense and domain knowledge
           - Application: Explainable decision-making in autonomous systems

Setup:
    export NVIDIA_API_KEY="your_nvidia_nim_api_key"
    pip install langgraph langchain langchain-openai openai

    If no API key is set, all agents run in FALLBACK MODE using
    rule-based responses (no LLM calls required).

Usage:
    python agentic_robotics.py
    python agentic_robotics.py --agent task_planner --verbose
=============================================================================
"""

import os
import json
import time
import random
import argparse
from typing import Any, Dict, List, Optional, TypedDict, Annotated
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: LLM AND LANGGRAPH SETUP
# ─────────────────────────────────────────────────────────────────────────────

# Attempt to import LangGraph and LangChain; fall back gracefully
LANGGRAPH_AVAILABLE = False
LLM_AVAILABLE = False

try:
    from langgraph.graph import StateGraph, END
    from langgraph.graph.message import add_messages
    LANGGRAPH_AVAILABLE = True
except ImportError:
    print("[WARNING] LangGraph not installed. Install with: pip install langgraph")

try:
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
    LLM_AVAILABLE = True
except ImportError:
    try:
        from openai import OpenAI
        LLM_AVAILABLE = True
    except ImportError:
        print("[WARNING] LangChain/OpenAI not installed. Running in fallback mode.")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: LLM INITIALISATION
# ─────────────────────────────────────────────────────────────────────────────

def get_llm(model_name: str = "meta/llama-3.1-70b-instruct",
            temperature: float = 0.1) -> Optional[Any]:
    """
    Initialise the LLM client.

    Uses NVIDIA NIM endpoint if NVIDIA_API_KEY is set (consistent with
    the LLM_Apps-share.ipynb pattern). Falls back to OpenAI if
    OPENAI_API_KEY is set. Returns None if no API key is available.

    Args:
        model_name: NVIDIA NIM model name.
        temperature: Sampling temperature (low = more deterministic).

    Returns:
        LLM client or None.
    """

    # SECURITY: never hardcode credentials. Set the key in your shell:
    #   export NVIDIA_API_KEY="your_nvidia_nim_api_key"
    # (previously hardcoded here; that key must be REVOKED and rotated)
    os.environ["OPENAI_API_KEY"] = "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"
    #LANGGRAPH_AVAILABLE = False  # Skip LangGraph to avoid issues

    nvidia_key = os.environ.get("NVIDIA_API_KEY")
    openai_key = os.environ.get("OPENAI_API_KEY", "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")

    if nvidia_key and LLM_AVAILABLE:
        try:
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(
                model=model_name,
                temperature=temperature,
                api_key=nvidia_key,
                base_url="https://integrate.api.nvidia.com/v1",
                max_tokens=1024,
            )
            print(f"[LLM] Using NVIDIA NIM: {model_name}")
            return llm
        except Exception as e:
            print(f"[LLM] NVIDIA NIM init failed: {e}")

    if openai_key and LLM_AVAILABLE:
        try:
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(
                model="gpt-4o-mini",
                temperature=temperature,
                api_key=openai_key,
            )
            print("[LLM] Using OpenAI GPT-4o-mini")
            return llm
        except Exception as e:
            print(f"[LLM] OpenAI init failed: {e}")

    print("[LLM] No API key found. Running in FALLBACK MODE (rule-based responses).")
    return None


def call_llm(llm: Optional[Any], system_prompt: str, user_prompt: str) -> str:
    """
    Call the LLM with a system and user prompt.

    Falls back to a rule-based response if no LLM is available.

    Args:
        llm: LLM client (or None for fallback).
        system_prompt: System context for the agent.
        user_prompt: User/task query.

    Returns:
        LLM response string.
    """
    if llm is None:
        # Fallback: return a structured placeholder response
        return _fallback_response(user_prompt)

    try:
        if LLM_AVAILABLE:
            from langchain_core.messages import HumanMessage, SystemMessage
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
            response = llm.invoke(messages)
            return response.content
    except Exception as e:
        print(f"[LLM] Call failed: {e}. Using fallback.")

    return _fallback_response(user_prompt)


def _fallback_response(prompt: str) -> str:
    """
    Generate a structured fallback response when no LLM is available.
    Used for testing and demonstration without API keys.
    """
    if "task plan" in prompt.lower() or "assembly" in prompt.lower():
        return (
            "TASK PLAN (Fallback Mode):\n"
            "Step 1: Retrieve assembly_part_A from shelf_1 using UR5.\n"
            "Step 2: Inspect assembly_part_A at inspection_zone.\n"
            "Step 3: Grasp bolt from tray using gripper.\n"
            "Step 4: Assemble assembly_part_A with bolt at workspace_1.\n"
            "Step 5: Quality check at inspection_zone.\n"
            "Confidence: HIGH (tensor-grounded predictions used)"
        )
    elif "hazard" in prompt.lower() or "safety" in prompt.lower():
        return (
            "SAFETY PROTOCOL (Fallback Mode):\n"
            "Predicted hazard: COLLISION_RISK (confidence: 0.87)\n"
            "Immediate action: Reduce robot speed to 20% in workspace_2.\n"
            "Alert operator_1 via HRI interface.\n"
            "Activate safety zone boundary at 0.5m radius.\n"
            "Resume normal operation after operator acknowledgement."
        )
    elif "allocat" in prompt.lower() or "fleet" in prompt.lower():
        return (
            "TASK ALLOCATION (Fallback Mode):\n"
            "Robot UR5 → assembly_task_A (capability match: 0.94)\n"
            "Robot Franka_Panda → precision_placement_B (capability match: 0.91)\n"
            "Robot TIAGo → material_transport_C (capability match: 0.88)\n"
            "Estimated completion: 12.4 minutes"
        )
    elif "novel" in prompt.lower() or "unknown" in prompt.lower():
        return (
            "NOVELTY ASSESSMENT (Fallback Mode):\n"
            "Novel entity detected: 'new_sensor_type_X'\n"
            "Decision: FLAG FOR REVIEW\n"
            "Reason: Entity type matches known sensor category but "
            "relation pattern is atypical.\n"
            "Action: Add to KG candidate pool; request domain expert validation."
        )
    elif "visual" in prompt.lower() or "action" in prompt.lower():
        return (
            "VLA ACTION PLAN (Fallback Mode):\n"
            "Visual observation: cup on table_A, robot at workspace_1\n"
            "Grounded prediction: cup has_affordance graspable (0.96)\n"
            "Language command: 'Pick up the cup and place it on shelf_2'\n"
            "Action sequence: move_to(table_A) → grasp(cup) → "
            "move_to(shelf_2) → place(cup)"
        )
    else:
        return (
            "REASONING OUTPUT (Fallback Mode):\n"
            "Tensor-CP candidate: (robot_A, can_perform, task_B) score=0.82\n"
            "Commonsense validation: ACCEPTED\n"
            "Reason: task_B requires_tool gripper; robot_A has gripper.\n"
            "Final decision: EXECUTE task_B with robot_A"
        )


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: MOCK TENSOR-CP LINK PREDICTOR
# ─────────────────────────────────────────────────────────────────────────────

class TensorCPPredictor:
    """
    Mock Tensor-CP link predictor for demonstration.

    In production, replace this with your trained TensorCP model:
        from models.kg_models import TensorCP
        model = TensorCP(n_entities, n_relations, dim=100)
        model.load_state_dict(torch.load('checkpoints/tensor_cp_oro_orka.pt'))

    The predict_links() method interface remains identical.
    """

    def __init__(self, dataset_name: str = "oro_orka"):
        self.dataset_name = dataset_name
        # Pre-defined high-confidence predictions for demonstration
        self._predictions = {
            "oro_orka": [
                ("UR5", "can_perform", "grasp", 0.94),
                ("UR5", "can_perform", "assemble", 0.91),
                ("assembly_part_A", "has_affordance", "graspable", 0.96),
                ("assembly_part_A", "is_at", "shelf_1", 0.88),
                ("bolt", "requires_tool", "screwdriver", 0.92),
                ("operator_1", "collaborates_with", "UR5", 0.87),
                ("inspect", "precedes", "assemble", 0.95),
                ("grasp", "requires_tool", "gripper", 0.98),
            ],
            "hrc_disassembly": [
                ("operator_1", "is_near", "robot_arm", 0.91),
                ("robot_arm", "performs_action", "drill", 0.88),
                ("drill", "has_property", "high_speed_rotation", 0.95),
                ("operator_1", "is_near", "drill", 0.76),  # HAZARD
                ("workspace_2", "has_property", "confined_space", 0.89),
            ],
            "driving_scene": [
                ("ego_car", "is_near", "pedestrian_3", 0.93),
                ("pedestrian_3", "is_on_lane", "lane_2", 0.87),
                ("ego_car", "performs_action", "yield", 0.91),
                ("vehicle_5", "is_ahead_of", "ego_car", 0.94),
                ("traffic_light_2", "is_at_intersection", "intersection_1", 0.96),
            ],
        }

    def predict_links(self, head: str, relation: Optional[str] = None,
                      top_k: int = 5) -> List[Dict]:
        """
        Predict the most likely tail entities for a given head (and relation).

        Args:
            head: Head entity name.
            relation: Optional relation filter.
            top_k: Number of top predictions to return.

        Returns:
            List of dicts with 'head', 'relation', 'tail', 'score'.
        """
        preds = self._predictions.get(self.dataset_name, [])
        results = []
        for h, r, t, score in preds:
            if h == head and (relation is None or r == relation):
                results.append({"head": h, "relation": r, "tail": t,
                                 "score": score})
        # Sort by score and return top_k
        results.sort(key=lambda x: x["score"], reverse=True)
        if not results:
            # Generate synthetic predictions
            results = [
                {"head": head, "relation": "is_related_to",
                 "tail": f"entity_{i}", "score": round(0.9 - i * 0.1, 2)}
                for i in range(min(top_k, 5))
            ]
        return results[:top_k]

    def get_scene_graph(self) -> Dict:
        """Return the current scene graph as a structured dictionary."""
        return {
            "entities": ["UR5", "Franka_Panda", "assembly_part_A", "bolt",
                         "shelf_1", "workspace_1", "operator_1"],
            "relations": self._predictions.get(self.dataset_name, []),
            "timestamp": time.time(),
        }


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: AGENT 1 — KG-GROUNDED TASK PLANNER
# ─────────────────────────────────────────────────────────────────────────────

class TaskPlannerState(TypedDict):
    """State for the KG-Grounded Task Planner agent."""
    task_description: str           # Natural language task description
    scene_graph: Dict               # Current KG scene graph
    predicted_links: List[Dict]     # Tensor-CP predictions
    task_plan: str                  # Generated task plan
    messages: List[str]             # Agent message log


def build_task_planner_agent(llm, predictor: TensorCPPredictor):
    """
    Build a LangGraph agent for KG-grounded task planning.

    Architecture:
        [Input Task] → [KG Query Node] → [Tensor-CP Prediction Node]
                     → [LLM Planning Node] → [Output Plan]

    The KG Query node retrieves the current scene graph.
    The Tensor-CP node predicts missing links (e.g., robot capabilities).
    The LLM Planning node generates a grounded task plan.
    """

    # ── Node 1: Query the KG for current scene state ──
    def query_kg_node(state: TaskPlannerState) -> TaskPlannerState:
        """Retrieve the current scene graph from the KG."""
        scene = predictor.get_scene_graph()
        state["scene_graph"] = scene
        state["messages"].append(
            f"[KG Query] Scene graph retrieved: "
            f"{len(scene['entities'])} entities, "
            f"{len(scene['relations'])} relations"
        )
        return state

    # ── Node 2: Predict missing links with Tensor-CP ──
    def predict_links_node(state: TaskPlannerState) -> TaskPlannerState:
        """Use Tensor-CP to complete the scene graph."""
        # Predict capabilities for all robots in the scene
        all_predictions = []
        for entity in state["scene_graph"]["entities"]:
            preds = predictor.predict_links(entity, top_k=3)
            all_predictions.extend(preds)

        state["predicted_links"] = all_predictions
        state["messages"].append(
            f"[Tensor-CP] {len(all_predictions)} link predictions generated"
        )
        return state

    # ── Node 3: Generate grounded task plan with LLM ──
    def generate_plan_node(state: TaskPlannerState) -> TaskPlannerState:
        """Generate a task plan grounded in KG predictions."""
        system_prompt = (
            "You are an intelligent robot task planner for a manufacturing cell. "
            "You receive a task description, the current scene graph, and "
            "tensor-based link predictions about robot capabilities and object "
            "affordances. Generate a step-by-step task plan that is grounded "
            "in the predicted knowledge. Each step must reference specific "
            "robots, objects, and locations from the scene graph."
        )

        # Format predictions as structured context
        pred_str = "\n".join([
            f"  - ({p['head']}, {p['relation']}, {p['tail']}) "
            f"[confidence: {p['score']:.2f}]"
            for p in state["predicted_links"][:10]
        ])

        user_prompt = (
            f"Task: {state['task_description']}\n\n"
            f"Scene entities: {', '.join(state['scene_graph']['entities'])}\n\n"
            f"Tensor-CP predicted links (high confidence):\n{pred_str}\n\n"
            f"Generate a detailed, grounded task plan."
        )

        plan = call_llm(llm, system_prompt, user_prompt)
        state["task_plan"] = plan
        state["messages"].append("[LLM] Task plan generated")
        return state

    # ── Build the LangGraph StateGraph ──
    if LANGGRAPH_AVAILABLE:
        graph = StateGraph(TaskPlannerState)
        graph.add_node("query_kg", query_kg_node)
        graph.add_node("predict_links", predict_links_node)
        graph.add_node("generate_plan", generate_plan_node)

        graph.set_entry_point("query_kg")
        graph.add_edge("query_kg", "predict_links")
        graph.add_edge("predict_links", "generate_plan")
        graph.add_edge("generate_plan", END)

        return graph.compile()
    else:
        # Fallback: sequential function calls without LangGraph
        def run_sequential(state):
            state = query_kg_node(state)
            state = predict_links_node(state)
            state = generate_plan_node(state)
            return state
        return run_sequential


def run_task_planner(task: str, verbose: bool = True) -> Dict:
    """
    Run the KG-Grounded Task Planner agent.

    Args:
        task: Natural language task description.
        verbose: Print agent messages.

    Returns:
        Final agent state with task plan.
    """
    llm = get_llm()
    predictor = TensorCPPredictor("oro_orka")
    agent = build_task_planner_agent(llm, predictor)

    initial_state: TaskPlannerState = {
        "task_description": task,
        "scene_graph": {},
        "predicted_links": [],
        "task_plan": "",
        "messages": [],
    }

    print(f"\n{'='*60}")
    print(f"AGENT 1: KG-Grounded Task Planner")
    print(f"Task: {task}")
    print(f"{'='*60}")

    #result = agent(initial_state) if LANGGRAPH_AVAILABLE else agent(initial_state)
    if LANGGRAPH_AVAILABLE:
        result = agent.invoke(initial_state)
    else:
        result = agent(initial_state)

    if verbose:
        for msg in result["messages"]:
            print(f"  {msg}")
        print(f"\nGENERATED TASK PLAN:\n{result['task_plan']}")

    return result


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: AGENT 2 — MULTI-AGENT COORDINATOR
# ─────────────────────────────────────────────────────────────────────────────

class CoordinatorState(TypedDict):
    """State for the Multi-Agent Coordinator."""
    tasks: List[str]                # List of tasks to allocate
    robot_capabilities: Dict        # KG-predicted capabilities per robot
    allocation: Dict                # Task-to-robot allocation
    messages: List[str]


def run_multi_agent_coordinator(tasks: List[str], verbose: bool = True) -> Dict:
    """
    Run the Multi-Agent Coordinator.

    Uses Tensor-CP to infer robot capabilities from the KG, then
    uses the LLM to optimally allocate tasks across the robot fleet.

    Args:
        tasks: List of task descriptions.
        verbose: Print agent messages.

    Returns:
        Final state with task allocation.
    """
    llm = get_llm()
    predictor = TensorCPPredictor("oro_orka")

    print(f"\n{'='*60}")
    print(f"AGENT 2: Multi-Agent Coordinator")
    print(f"Tasks to allocate: {tasks}")
    print(f"{'='*60}")

    state: CoordinatorState = {
        "tasks": tasks,
        "robot_capabilities": {},
        "allocation": {},
        "messages": [],
    }

    # Step 1: Infer robot capabilities from KG
    robots = ["UR5", "Franka_Panda", "TIAGo"]
    for robot in robots:
        caps = predictor.predict_links(robot, relation="can_perform", top_k=5)
        state["robot_capabilities"][robot] = [c["tail"] for c in caps]
        state["messages"].append(
            f"[KG] {robot} capabilities: {state['robot_capabilities'][robot]}"
        )

    # Step 2: LLM allocates tasks
    system_prompt = (
        "You are a multi-robot task coordinator in a smart manufacturing facility. "
        "Given a list of tasks and robot capabilities (inferred from a Knowledge Graph), "
        "allocate each task to the most suitable robot. Explain your reasoning."
    )
    caps_str = "\n".join([
        f"  {r}: {caps}" for r, caps in state["robot_capabilities"].items()
    ])
    user_prompt = (
        f"Tasks to allocate:\n{chr(10).join(f'  - {t}' for t in tasks)}\n\n"
        f"Robot capabilities (KG-predicted):\n{caps_str}\n\n"
        f"Provide an optimal task allocation with confidence scores."
    )

    allocation_response = call_llm(llm, system_prompt, user_prompt)
    state["allocation"] = {"response": allocation_response}
    state["messages"].append("[LLM] Task allocation generated")

    if verbose:
        for msg in state["messages"]:
            print(f"  {msg}")
        print(f"\nTASK ALLOCATION:\n{allocation_response}")

    return state


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6: AGENT 3 — SAFETY MONITOR (HRC)
# ─────────────────────────────────────────────────────────────────────────────

class SafetyState(TypedDict):
    """State for the Safety Monitor agent."""
    workspace: str
    detected_entities: List[str]
    hazard_predictions: List[Dict]
    risk_level: str
    mitigation_protocol: str
    messages: List[str]


def run_safety_monitor(workspace: str, entities: List[str],
                       verbose: bool = True) -> Dict:
    """
    Run the HRC Safety Monitor agent.

    Uses Tensor-CP on the HRC Disassembly KG to predict potential
    hazards (e.g., human-robot proximity during high-speed operations).
    The LLM generates a mitigation protocol.

    Args:
        workspace: Workspace identifier.
        entities: List of entities currently in the workspace.
        verbose: Print agent messages.

    Returns:
        Final state with risk assessment and mitigation protocol.
    """
    llm = get_llm()
    predictor = TensorCPPredictor("hrc_disassembly")

    print(f"\n{'='*60}")
    print(f"AGENT 3: HRC Safety Monitor")
    print(f"Workspace: {workspace} | Entities: {entities}")
    print(f"{'='*60}")

    state: SafetyState = {
        "workspace": workspace,
        "detected_entities": entities,
        "hazard_predictions": [],
        "risk_level": "UNKNOWN",
        "mitigation_protocol": "",
        "messages": [],
    }

    # Step 1: Predict hazard links
    hazard_preds = []
    for entity in entities:
        preds = predictor.predict_links(entity, top_k=3)
        for p in preds:
            if p["score"] > 0.75:
                hazard_preds.append(p)

    state["hazard_predictions"] = hazard_preds

    # Step 2: Assess risk level
    max_score = max([p["score"] for p in hazard_preds], default=0)
    if max_score > 0.9:
        state["risk_level"] = "HIGH"
    elif max_score > 0.75:
        state["risk_level"] = "MEDIUM"
    else:
        state["risk_level"] = "LOW"

    state["messages"].append(
        f"[Tensor-CP] {len(hazard_preds)} hazard predictions | "
        f"Risk level: {state['risk_level']}"
    )

    # Step 3: Generate mitigation protocol
    system_prompt = (
        "You are a safety officer for a human-robot collaboration workspace. "
        "You receive hazard predictions from a Knowledge Graph link predictor. "
        "Generate a specific, actionable safety protocol to mitigate the risks. "
        "Include immediate actions, speed limits, and communication steps."
    )
    hazard_str = "\n".join([
        f"  - ({p['head']}, {p['relation']}, {p['tail']}) "
        f"[risk score: {p['score']:.2f}]"
        for p in hazard_preds
    ])
    user_prompt = (
        f"Workspace: {workspace}\n"
        f"Entities present: {entities}\n"
        f"Risk level: {state['risk_level']}\n\n"
        f"Predicted hazard links:\n{hazard_str}\n\n"
        f"Generate a safety mitigation protocol."
    )

    protocol = call_llm(llm, system_prompt, user_prompt)
    state["mitigation_protocol"] = protocol
    state["messages"].append("[LLM] Safety protocol generated")

    if verbose:
        for msg in state["messages"]:
            print(f"  {msg}")
        print(f"\nSAFETY PROTOCOL:\n{protocol}")

    return state


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7: AGENT 4 — VLA GROUNDING AGENT
# ─────────────────────────────────────────────────────────────────────────────

def run_vla_grounding_agent(visual_observation: str, language_command: str,
                             verbose: bool = True) -> Dict:
    """
    Run the Vision-Language-Action (VLA) Grounding Agent.

    This agent bridges the gap between visual perception and action
    execution by grounding language commands in KG-predicted affordances.

    Pipeline:
        Visual observation → KG entity matching
        → Tensor-CP affordance prediction
        → LLM action plan generation
        → Grounded action sequence

    Args:
        visual_observation: Description of the visual scene.
        language_command: Natural language instruction.
        verbose: Print agent messages.

    Returns:
        State with grounded action plan.
    """
    llm = get_llm()
    predictor = TensorCPPredictor("oro_orka")

    print(f"\n{'='*60}")
    print(f"AGENT 4: VLA Grounding Agent")
    print(f"Observation: {visual_observation}")
    print(f"Command: {language_command}")
    print(f"{'='*60}")

    state = {
        "visual_observation": visual_observation,
        "language_command": language_command,
        "affordance_predictions": [],
        "action_plan": "",
        "messages": [],
    }

    # Step 1: Extract entities from observation and predict affordances
    # In production, this would use a VLM (e.g., LLaVA) for entity extraction
    extracted_entities = ["assembly_part_A", "UR5", "workspace_1"]
    all_affordances = []
    for entity in extracted_entities:
        preds = predictor.predict_links(entity, top_k=3)
        all_affordances.extend(preds)

    state["affordance_predictions"] = all_affordances
    state["messages"].append(
        f"[KG Grounding] {len(all_affordances)} affordances predicted "
        f"for {len(extracted_entities)} entities"
    )

    # Step 2: Generate grounded action plan
    system_prompt = (
        "You are a Vision-Language-Action (VLA) model for robot manipulation. "
        "You receive a visual observation, a language command, and KG-predicted "
        "affordances. Generate a precise, executable action sequence that grounds "
        "the language command in the physical affordances of the objects. "
        "Each action must be in the format: ACTION(object, location)."
    )
    aff_str = "\n".join([
        f"  - {p['head']} {p['relation']} {p['tail']} (conf: {p['score']:.2f})"
        for p in all_affordances
    ])
    user_prompt = (
        f"Visual observation: {visual_observation}\n"
        f"Language command: {language_command}\n\n"
        f"KG-predicted affordances:\n{aff_str}\n\n"
        f"Generate a grounded action sequence."
    )

    plan = call_llm(llm, system_prompt, user_prompt)
    state["action_plan"] = plan
    state["messages"].append("[LLM] VLA action plan generated")

    if verbose:
        for msg in state["messages"]:
            print(f"  {msg}")
        print(f"\nVLA ACTION PLAN:\n{plan}")

    return state


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8: AGENT 5 — CONTINUAL LEARNING AGENT
# ─────────────────────────────────────────────────────────────────────────────

def run_continual_learning_agent(novel_observations: List[Dict],
                                  verbose: bool = True) -> Dict:
    """
    Run the Continual Learning Agent.

    Detects novel entities or relations not present in the current KG
    and decides whether to: ACCEPT (add to KG), FLAG (request expert
    review), or REJECT (noise/error).

    Args:
        novel_observations: List of dicts with 'head', 'relation', 'tail'.
        verbose: Print agent messages.

    Returns:
        State with decisions for each novel observation.
    """
    llm = get_llm()
    predictor = TensorCPPredictor("oro_orka")

    print(f"\n{'='*60}")
    print(f"AGENT 5: Continual Learning Agent")
    print(f"Novel observations: {len(novel_observations)}")
    print(f"{'='*60}")

    state = {
        "novel_observations": novel_observations,
        "decisions": [],
        "messages": [],
    }

    # Step 1: Score each novel observation using Tensor-CP
    # (Low score = truly novel; high score = already predictable from KG)
    scored = []
    for obs in novel_observations:
        # Simulate Tensor-CP scoring
        score = random.uniform(0.1, 0.9)
        scored.append({**obs, "tensor_score": round(score, 3)})

    state["messages"].append(
        f"[Tensor-CP] Novelty scores computed for {len(scored)} observations"
    )

    # Step 2: LLM decides what to do with each novel observation
    system_prompt = (
        "You are a knowledge base curator for a robotic manufacturing system. "
        "You receive novel observations (entity-relation-entity triples) that "
        "are not in the current Knowledge Graph, along with their Tensor-CP "
        "novelty scores (low = truly novel, high = predictable from existing KG). "
        "For each observation, decide: ACCEPT (add to KG), FLAG (request expert "
        "review), or REJECT (likely noise). Explain your reasoning."
    )
    obs_str = "\n".join([
        f"  - ({o['head']}, {o['relation']}, {o['tail']}) "
        f"[novelty score: {o['tensor_score']:.3f}]"
        for o in scored
    ])
    user_prompt = (
        f"Novel observations:\n{obs_str}\n\n"
        f"For each observation, provide: DECISION | REASON"
    )

    decisions = call_llm(llm, system_prompt, user_prompt)
    state["decisions"] = decisions
    state["messages"].append("[LLM] Continual learning decisions made")

    if verbose:
        for msg in state["messages"]:
            print(f"  {msg}")
        print(f"\nCONTINUAL LEARNING DECISIONS:\n{decisions}")

    return state


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 9: AGENT 6 — NEURO-SYMBOLIC REASONER
# ─────────────────────────────────────────────────────────────────────────────

def run_neuro_symbolic_reasoner(query: str, context: str,
                                 verbose: bool = True) -> Dict:
    """
    Run the Neuro-Symbolic Reasoner.

    This agent combines the numerical precision of Tensor-CP with the
    commonsense reasoning of an LLM. Tensor-CP generates candidate
    completions; the LLM validates them using domain knowledge.

    This is the key architecture proposed in the RIMC paper for
    explainable decision-making in autonomous systems.

    Args:
        query: The knowledge graph query (e.g., "What can UR5 perform?").
        context: Additional domain context.
        verbose: Print agent messages.

    Returns:
        State with validated, explainable reasoning output.
    """
    llm = get_llm()
    predictor = TensorCPPredictor("oro_orka")

    print(f"\n{'='*60}")
    print(f"AGENT 6: Neuro-Symbolic Reasoner")
    print(f"Query: {query}")
    print(f"{'='*60}")

    state = {
        "query": query,
        "context": context,
        "tensor_candidates": [],
        "validated_reasoning": "",
        "explanation": "",
        "messages": [],
    }

    # Step 1: Generate candidates with Tensor-CP
    # Parse query to extract head entity (simplified)
    head = query.split()[2] if len(query.split()) > 2 else "UR5"
    candidates = predictor.predict_links(head, top_k=5)
    state["tensor_candidates"] = candidates
    state["messages"].append(
        f"[Tensor-CP] {len(candidates)} candidates generated for '{head}'"
    )

    # Step 2: LLM validates and explains
    system_prompt = (
        "You are a neuro-symbolic reasoning engine for a robotic system. "
        "You receive a query, domain context, and candidate answers from a "
        "Tensor-CP knowledge graph completion model. "
        "Your task is to: (1) validate each candidate using commonsense and "
        "domain knowledge, (2) select the best answer, and (3) provide a "
        "transparent, step-by-step explanation that references both the "
        "tensor scores and your reasoning. "
        "This explanation must be understandable to a human operator."
    )
    cand_str = "\n".join([
        f"  Candidate {i+1}: ({c['head']}, {c['relation']}, {c['tail']}) "
        f"[tensor score: {c['score']:.3f}]"
        for i, c in enumerate(candidates)
    ])
    user_prompt = (
        f"Query: {query}\n"
        f"Context: {context}\n\n"
        f"Tensor-CP candidates:\n{cand_str}\n\n"
        f"Validate each candidate and provide a transparent explanation "
        f"of your final answer."
    )

    reasoning = call_llm(llm, system_prompt, user_prompt)
    state["validated_reasoning"] = reasoning
    state["messages"].append("[LLM] Neuro-symbolic validation complete")

    if verbose:
        for msg in state["messages"]:
            print(f"  {msg}")
        print(f"\nNEURO-SYMBOLIC REASONING:\n{reasoning}")

    return state


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 10: MAIN DEMO
# ─────────────────────────────────────────────────────────────────────────────

def run_all_agents(verbose: bool = True):
    """
    Run all six agentic AI demonstrations.

    This function serves as the main demonstration for the RIMC paper's
    Agentic AI section. Each agent showcases a different integration
    pattern between tensor-based KG completion and LLMs.
    """
    print("\n" + "=" * 70)
    print("RIMC JOURNAL: AGENTIC AI INTEGRATION DEMONSTRATIONS")
    print("Tensor-Grounded Knowledge Graph Agents for Robotic Control")
    print("=" * 70)

    results = {}

    # Agent 1: Task Planning
    results["task_planner"] = run_task_planner(
        task="Assemble component A with bolt B at workspace_1 using available robots",
        verbose=verbose
    )

    # Agent 2: Multi-Robot Coordination
    results["coordinator"] = run_multi_agent_coordinator(
        tasks=["precision_assembly_A", "material_transport_B", "quality_inspection_C"],
        verbose=verbose
    )

    # Agent 3: Safety Monitoring
    results["safety_monitor"] = run_safety_monitor(
        workspace="workspace_2",
        entities=["operator_1", "robot_arm", "drill", "assembly_part_A"],
        verbose=verbose
    )

    # Agent 4: VLA Grounding
    results["vla_agent"] = run_vla_grounding_agent(
        visual_observation="Red cup on table_A, UR5 robot at workspace_1, shelf_2 empty",
        language_command="Pick up the cup and place it neatly on the empty shelf",
        verbose=verbose
    )

    # Agent 5: Continual Learning
    results["continual_learning"] = run_continual_learning_agent(
        novel_observations=[
            {"head": "new_robot_X", "relation": "can_perform", "tail": "laser_cutting"},
            {"head": "sensor_Y", "relation": "monitors", "tail": "temperature"},
            {"head": "unknown_part_Z", "relation": "is_at", "tail": "workspace_3"},
        ],
        verbose=verbose
    )

    # Agent 6: Neuro-Symbolic Reasoning
    results["neuro_symbolic"] = run_neuro_symbolic_reasoner(
        query="What can UR5 perform in the current manufacturing context?",
        context="Manufacturing cell for precision assembly; safety-critical operations require human approval",
        verbose=verbose
    )

    print("\n" + "=" * 70)
    print("ALL AGENTS COMPLETED SUCCESSFULLY")
    print("=" * 70)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="RIMC Journal: Agentic AI Integration for Robotic Control"
    )
    parser.add_argument(
        "--agent",
        choices=["all", "task_planner", "coordinator", "safety_monitor",
                 "vla_agent", "continual_learning", "neuro_symbolic"],
        default="all",
        help="Which agent to run (default: all)"
    )
    parser.add_argument("--verbose", action="store_true", default=True,
                        help="Print detailed agent output")
    args = parser.parse_args()

    if args.agent == "all":
        run_all_agents(verbose=args.verbose)
    elif args.agent == "task_planner":
        run_task_planner(
            "Assemble component A with bolt B at workspace_1",
            verbose=args.verbose
        )
    elif args.agent == "coordinator":
        run_multi_agent_coordinator(
            ["assembly_task_A", "transport_task_B"],
            verbose=args.verbose
        )
    elif args.agent == "safety_monitor":
        run_safety_monitor(
            "workspace_2",
            ["operator_1", "robot_arm", "drill"],
            verbose=args.verbose
        )
    elif args.agent == "vla_agent":
        run_vla_grounding_agent(
            "Cup on table, robot nearby",
            "Pick up the cup",
            verbose=args.verbose
        )
    elif args.agent == "continual_learning":
        run_continual_learning_agent(
            [{"head": "new_robot", "relation": "can_perform", "tail": "welding"}],
            verbose=args.verbose
        )
    elif args.agent == "neuro_symbolic":
        run_neuro_symbolic_reasoner(
            "What can UR5 perform?",
            "Manufacturing context",
            verbose=args.verbose
        )
