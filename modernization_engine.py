"""
Multi-Agent LangGraph Backend: Private Cloud Modernization Strategy Comparison Engine.

Patterns implemented (combining Mission 7 patterns):
1. Router Pattern (`intake_router`): Profiles the enterprise workload, classifies the
   modernization archetype, sets dynamic decision weights, and selects 3 competing
   candidate strategies.
2. Orchestrator-Worker Parallel Fan-Out (`orchestrator` -> `Send` x3 `strategy_specialist`):
   Dispatches 3 context-isolated ReAct tool-using agents concurrently. Each specialist
   calls deterministic FinOps, Compliance, and Migration Risk tools to build a grounded
   StrategyDossier.
3. Maker-Checker / Reflection Loop (`synthesizer` <-> `auditor`):
   The Synthesizer produces an executive recommendation, trade-off analysis, and
   phased roadmap. An independent Auditor verifies constraint alignment (budget,
   timeline, compliance, and tool-metric accuracy) and can trigger a targeted revision.
"""

from __future__ import annotations

import json
import operator
import time
from typing import Annotated, Any, Dict, List, Literal, TypedDict

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from llm_config import GROQ_MODEL, get_groq_model
from tools_private_cloud import (
    STRATEGY_CATALOG,
    compute_compliance_metrics,
    compute_migration_risk,
    compute_tco_metrics,
)

StrategyId = Literal[
    "hci_replatform",
    "openshift_virt_k8s",
    "openstack_sovereign",
    "vmware_vcf_modernize",
    "hybrid_strangler_burst",
]

MAX_REVISIONS = 1


# ---------------------------------------------------------------------------
# Pydantic Schemas for Structured Agent Outputs
# ---------------------------------------------------------------------------
class WorkloadInput(BaseModel):
    organization_name: str = Field(default="Enterprise FinCorp")
    industry: str = Field(default="Banking & Financial Services")
    primary_driver: str = Field(
        description="Core business/technical problem driving Private Cloud modernization"
    )
    current_platform: str = Field(default="VMware vSphere 7 + 3-Tier SAN")
    vm_count: int = Field(default=320, ge=10, le=10000)
    total_vcpus: int = Field(default=2400, ge=40)
    ram_tb: float = Field(default=12.0, ge=0.5)
    storage_tb: float = Field(default=180.0, ge=5.0)
    current_annual_spend_usd: float = Field(default=1450000.0, ge=50000.0)
    budget_3yr_ceiling_usd: float = Field(default=3800000.0, ge=100000.0)
    target_timeline_weeks: int = Field(default=28, ge=8, le=156)
    compliance_frameworks: str = Field(default="RBI, DPDP, ISO27001")
    air_gapped_required: bool = Field(default=False)
    has_legacy_db_pinning: bool = Field(default=True)
    max_downtime_hours: float = Field(default=2.0, ge=0.0)
    hybrid_stateless_pct: int = Field(default=25, ge=0, le=90)
    ai_gpu_priority: str = Field(default="Medium - preparing private RAG & analytics clusters")


class ScenarioRouting(BaseModel):
    archetype: Literal[
        "vmware_license_shock",
        "regulated_core_modernization",
        "cloud_native_ai_platform",
        "hybrid_sovereign_burst",
    ] = Field(description="Dominant modernization archetype for this workload")
    archetype_rationale: str = Field(
        description="2 concise sentences explaining why this archetype fits the scenario"
    )
    selected_strategies: List[StrategyId] = Field(
        description="Exactly 3 distinct strategy_id values best suited to compare for this scenario"
    )
    cost_weight: int = Field(ge=10, le=60, description="Weight for TCO/ROI (must sum to 100 with others)")
    speed_weight: int = Field(ge=10, le=60, description="Weight for migration speed/ease")
    risk_weight: int = Field(ge=10, le=60, description="Weight for compliance & cutover safety")
    portability_weight: int = Field(ge=10, le=60, description="Weight for lock-in freedom & AI readiness")


class StrategyDossier(BaseModel):
    strategy_id: str
    executive_pitch: str = Field(description="2-3 sentence summary tailored to this workload")
    key_strengths: List[str] = Field(description="3 concise, metric-backed strengths")
    key_tradeoffs: List[str] = Field(description="3 concise risks or drawbacks")
    architecture_recommendation: str = Field(
        description="Specific target topology & database/networking guidance (2-3 sentences)"
    )
    fit_verdict: Literal["Strong Fit", "Conditional Fit", "High-Risk Fit"]


class ExecutiveSynthesis(BaseModel):
    recommended_strategy_id: StrategyId
    runner_up_strategy_id: StrategyId
    headline: str = Field(description="Crisp executive headline naming the winner and primary financial/risk outcome")
    executive_summary: str = Field(description="4-5 sentences comparing the 3 strategies with exact numbers")
    why_winner_wins: List[str] = Field(description="3 concrete reasons backed by TCO, compliance, and timeline metrics")
    when_to_pick_runner_up: str = Field(description="1-2 sentences on when the runner-up would be preferred")
    phased_roadmap: List[str] = Field(
        description="4 chronological execution phases (Phase 1 to Phase 4) with week ranges and deliverables"
    )
    critical_mitigations: List[str] = Field(
        description="3 actionable engineering/FinOps guardrails for cutover, licensing, or compliance"
    )


class AuditVerdict(BaseModel):
    passed: bool = Field(
        description="True only if recommendation aligns with budget/timeline/compliance constraints and cites accurate numbers"
    )
    quality_score: int = Field(ge=1, le=100)
    findings: List[str] = Field(description="2-4 specific audit checks performed (passed or failed)")
    required_fix: str = Field(
        description="Exact correction needed if passed=False, or 'None - verified against constraints and tool metrics.'"
    )


# ---------------------------------------------------------------------------
# Graph State Definitions
# ---------------------------------------------------------------------------
class EngineState(TypedDict):
    workload: Dict[str, Any]
    routing: Dict[str, Any]
    weights: Dict[str, int]
    candidate_strategies: List[str]
    dossiers: Annotated[List[Dict[str, Any]], operator.add]
    scorecard: List[Dict[str, Any]]
    synthesis: Dict[str, Any]
    audit: Dict[str, Any]
    revisions: int
    trace: Annotated[List[Dict[str, Any]], operator.add]


class WorkerState(TypedDict):
    workload: Dict[str, Any]
    strategy_id: str
    weights: Dict[str, int]
    archetype: str


# ---------------------------------------------------------------------------
# Deterministic Scoring Helper
# ---------------------------------------------------------------------------
def compute_weighted_scorecard(
    dossiers: List[Dict[str, Any]],
    weights: Dict[str, int],
    budget_ceiling: float,
    target_weeks: int,
) -> List[Dict[str, Any]]:
    """Compute transparent, reproducible scores from deterministic tool outputs."""
    rows: List[Dict[str, Any]] = []
    for d in dossiers:
        tco = d["tco_metrics"]
        comp = d["compliance_metrics"]
        mig = d["migration_metrics"]

        savings_ratio = tco["net_3yr_savings_usd"] / max(1.0, tco["status_quo_3yr_tco_usd"])
        cost_score = round(max(15.0, min(98.0, 56.0 + savings_ratio * 115.0)), 1)
        if tco["total_3yr_tco_usd"] > budget_ceiling:
            cost_score = round(max(10.0, cost_score - 12.0), 1)

        timeline_penalty = max(0.0, tco["timeline_weeks"] - target_weeks) * 1.8
        speed_score = round(
            max(
                15.0,
                min(
                    98.0,
                    (92.0 - max(0.0, tco["timeline_weeks"] - 8.0) * 1.4 - timeline_penalty) * 0.55
                    + mig["migration_readiness_score"] * 0.45,
                ),
            ),
            1,
        )

        blocker_penalty = len(comp.get("blockers", [])) * 16.0
        risk_compliance_score = round(
            max(
                15.0,
                min(
                    98.0,
                    comp["compliance_score"] * 0.60
                    + mig["migration_readiness_score"] * 0.40
                    - blocker_penalty,
                ),
            ),
            1,
        )

        portability_ai_score = round(
            tco["lock_in_freedom_score"] * 0.55 + tco["ai_readiness_score"] * 0.45, 1
        )

        weighted_total = round(
            (
                cost_score * weights["cost"]
                + speed_score * weights["speed"]
                + risk_compliance_score * weights["risk"]
                + portability_ai_score * weights["portability"]
            )
            / 100.0,
            1,
        )

        rows.append(
            {
                "strategy_id": d["strategy_id"],
                "short_name": tco["short_name"],
                "strategy_name": tco["strategy_name"],
                "fit_verdict": d["dossier"]["fit_verdict"],
                "weighted_score": weighted_total,
                "cost_score": cost_score,
                "speed_score": speed_score,
                "risk_compliance_score": risk_compliance_score,
                "portability_ai_score": portability_ai_score,
                "total_3yr_tco_usd": tco["total_3yr_tco_usd"],
                "net_3yr_savings_usd": tco["net_3yr_savings_usd"],
                "roi_pct": tco["roi_pct"],
                "payback_months": tco["payback_months"],
                "timeline_weeks": tco["timeline_weeks"],
                "node_count": tco["node_count"],
                "within_budget": tco["total_3yr_tco_usd"] <= budget_ceiling,
                "within_timeline": tco["timeline_weeks"] <= target_weeks,
            }
        )

    rows.sort(key=lambda r: r["weighted_score"], reverse=True)
    return rows


# ---------------------------------------------------------------------------
# LangGraph Nodes
# ---------------------------------------------------------------------------
def intake_router(state: EngineState) -> Dict[str, Any]:
    """Level 1 Router: Classify workload archetype, normalize weights, pick 3 strategies."""
    t0 = time.perf_counter()
    w = state["workload"]

    router_llm = get_groq_model(temperature=0.0, max_tokens=300, reasoning_effort="low").with_structured_output(
        ScenarioRouting
    )

    prompt = (
        "Classify this Private Cloud workload and pick 3 DISTINCT strategy IDs from: "
        "hci_replatform, openshift_virt_k8s, openstack_sovereign, vmware_vcf_modernize, hybrid_strangler_burst.\n"
        f"Org: {w['organization_name']} ({w['industry']}) | Stack: {w['current_platform']}\n"
        f"Driver: {w['primary_driver']}\n"
        f"Scale: {w['vm_count']} VMs, {w['total_vcpus']} vCPU, {w['ram_tb']}TB RAM, {w['storage_tb']}TB Disk\n"
        f"Spend: ${w['current_annual_spend_usd']:,.0f}/yr | 3Yr Budget: ${w['budget_3yr_ceiling_usd']:,.0f} | Target: {w['target_timeline_weeks']}w\n"
        f"Compliance: {w['compliance_frameworks']} | AirGap: {w['air_gapped_required']} | DBPinning: {w['has_legacy_db_pinning']} | AI: {w['ai_gpu_priority']}\n"
        "Set integer weights (cost_weight, speed_weight, risk_weight, portability_weight) summing to 100."
    )

    routing = router_llm.invoke(prompt)

    # Guarantee 3 unique valid strategy IDs
    valid_pool = list(STRATEGY_CATALOG.keys())
    unique_strategies: List[str] = []
    for sid in routing.selected_strategies:
        if sid in valid_pool and sid not in unique_strategies:
            unique_strategies.append(sid)
    for fallback in valid_pool:
        if len(unique_strategies) >= 3:
            break
        if fallback not in unique_strategies:
            unique_strategies.append(fallback)

    # Normalize weights cleanly to sum to 100
    raw_sum = routing.cost_weight + routing.speed_weight + routing.risk_weight + routing.portability_weight
    if raw_sum <= 0:
        weights = {"cost": 30, "speed": 20, "risk": 30, "portability": 20}
    else:
        c = round(routing.cost_weight * 100 / raw_sum)
        s = round(routing.speed_weight * 100 / raw_sum)
        r = round(routing.risk_weight * 100 / raw_sum)
        p = 100 - (c + s + r)
        weights = {"cost": c, "speed": s, "risk": r, "portability": max(5, p)}

    elapsed = round(time.perf_counter() - t0, 2)
    routing_dict = routing.model_dump()
    routing_dict["selected_strategies"] = unique_strategies

    return {
        "routing": routing_dict,
        "weights": weights,
        "candidate_strategies": unique_strategies,
        "trace": [
            {
                "stage": "1. Intake Router",
                "agent": "Scenario Profiler & Router",
                "duration_sec": elapsed,
                "summary": (
                    f"Archetype: `{routing.archetype}` | Selected 3 strategies: "
                    + ", ".join(STRATEGY_CATALOG[s]["short_name"] for s in unique_strategies)
                    + f" | Weights (Cost/Speed/Risk/Portability): {weights['cost']}/{weights['speed']}/{weights['risk']}/{weights['portability']}"
                ),
            }
        ],
    }


def fan_out_specialists(state: EngineState) -> List[Send]:
    """Level 2 Orchestrator Fan-Out: Launch 3 Strategy Specialists concurrently via Send."""
    return [
        Send(
            "strategy_specialist",
            {
                "workload": state["workload"],
                "strategy_id": sid,
                "weights": state["weights"],
                "archetype": state["routing"]["archetype"],
            },
        )
        for sid in state["candidate_strategies"]
    ]


def strategy_specialist(state: WorkerState) -> Dict[str, Any]:
    """
    Level 2 Specialist Worker: Context-isolated ReAct agent with domain tools.
    Uses single-argument scoped tools bound to the workload for reliable Groq tool calling,
    plus deterministic fallback if the model hits a transient tool_use_failed error.
    """
    t0 = time.perf_counter()
    w = state["workload"]
    sid = state["strategy_id"]
    spec = STRATEGY_CATALOG[sid]

    tco_metrics = compute_tco_metrics(
        strategy_id=sid,
        vm_count=int(w["vm_count"]),
        total_vcpus=int(w["total_vcpus"]),
        ram_tb=float(w["ram_tb"]),
        storage_tb=float(w["storage_tb"]),
        current_annual_spend_usd=float(w["current_annual_spend_usd"]),
        hybrid_stateless_pct=int(w["hybrid_stateless_pct"]),
    )
    compliance_metrics = compute_compliance_metrics(
        strategy_id=sid,
        compliance_frameworks=str(w["compliance_frameworks"]),
        air_gapped_required=bool(w["air_gapped_required"]),
    )
    migration_metrics = compute_migration_risk(
        strategy_id=sid,
        vm_count=int(w["vm_count"]),
        has_legacy_db_pinning=bool(w["has_legacy_db_pinning"]),
        max_downtime_hours=float(w["max_downtime_hours"]),
    )

    @tool
    def inspect_strategy_metrics(scope: str) -> str:
        """Fetch verified FinOps TCO, compliance, and migration metrics for this strategy.
        Pass scope='all' to get all verified numbers in one call."""
        return (
            f"TCO: 3yr=${tco_metrics['total_3yr_tco_usd']:,} vs StatusQuo=${tco_metrics['status_quo_3yr_tco_usd']:,}, "
            f"Savings=${tco_metrics['net_3yr_savings_usd']:,}, ROI={tco_metrics['roi_pct']}%, "
            f"Payback={tco_metrics['payback_months']}mo, Nodes={tco_metrics['node_count']}, "
            f"CapEx=${tco_metrics['hw_capex_usd']:,}, Lic3Yr=${tco_metrics['three_yr_license_usd']:,}, "
            f"Weeks={tco_metrics['timeline_weeks']}, LockInFreedom={tco_metrics['lock_in_freedom_score']}/100, "
            f"AIReady={tco_metrics['ai_readiness_score']}/100. | "
            f"Compliance: {compliance_metrics['compliance_score']}/100, "
            f"Blockers={compliance_metrics['blockers'] or 'None'}, Notes={compliance_metrics['findings']}. | "
            f"Migration: Readiness={migration_metrics['migration_readiness_score']}/100, "
            f"Downtime={migration_metrics['downtime_profile']}, Risks={migration_metrics['key_risks']}"
        )

    agent_llm = get_groq_model(temperature=0.0, max_tokens=320, reasoning_effort="low")
    specialist_agent = create_agent(
        model=agent_llm,
        tools=[inspect_strategy_metrics],
        system_prompt=(
            "Evaluate ONLY the assigned Private Cloud strategy. Call inspect_strategy_metrics('all') once, "
            "then write 3 short sentences citing only the verified numbers, strengths, and risks."
        ),
    )

    task_msg = (
        f"Strategy '{sid}' ({spec['name']}) for {w['organization_name']} ({state['archetype']}). "
        f"Budget=${w['budget_3yr_ceiling_usd']:,.0f}, Target={w['target_timeline_weeks']}w, "
        f"AirGap={w['air_gapped_required']}, AI={w['ai_gpu_priority']}."
    )

    executed_tools: List[str] = []
    agent_notes = ""
    for attempt in range(2):
        try:
            agent_result = specialist_agent.invoke({"messages": [HumanMessage(content=task_msg)]})
            for msg in agent_result["messages"]:
                if isinstance(msg, ToolMessage):
                    executed_tools.append(msg.name)
            agent_notes = agent_result["messages"][-1].content.strip()
            break
        except Exception as exc:
            if attempt == 1:
                agent_notes = (
                    f"Direct tool fallback ({type(exc).__name__}): "
                    + inspect_strategy_metrics.invoke({"scope": "all"})
                )

    dossier_llm = get_groq_model(temperature=0.0, max_tokens=450, reasoning_effort="low").with_structured_output(
        StrategyDossier
    )
    dossier_obj = dossier_llm.invoke(
        f"Build StrategyDossier for '{sid}' ({spec['name']}). Keep bullets under 15 words.\n"
        f"Notes: {agent_notes}\n"
        f"Verified: {inspect_strategy_metrics.invoke({'scope': 'all'})}"
    )
    dossier_dict = dossier_obj.model_dump()

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "dossiers": [
            {
                "strategy_id": sid,
                "dossier": dossier_dict,
                "tco_metrics": tco_metrics,
                "compliance_metrics": compliance_metrics,
                "migration_metrics": migration_metrics,
                "tools_invoked": executed_tools or ["inspect_strategy_metrics (direct)"],
            }
        ],
        "trace": [
            {
                "stage": "2. Parallel Specialist",
                "agent": f"Specialist: {spec['short_name']}",
                "duration_sec": elapsed,
                "summary": (
                    f"Tools called: {', '.join(executed_tools) if executed_tools else 'direct verified metrics'} | "
                    f"3-Yr TCO: ${tco_metrics['total_3yr_tco_usd']:,} | "
                    f"Timeline: {tco_metrics['timeline_weeks']} wks | Verdict: {dossier_dict['fit_verdict']}"
                ),
            }
        ],
    }


def synthesizer(state: EngineState) -> Dict[str, Any]:
    """Level 3 Maker: Builds normalized scorecard and ExecutiveSynthesis (or revises on audit feedback)."""
    t0 = time.perf_counter()
    w = state["workload"]
    revisions = state.get("revisions", 0)

    scorecard = compute_weighted_scorecard(
        dossiers=state["dossiers"],
        weights=state["weights"],
        budget_ceiling=float(w["budget_3yr_ceiling_usd"]),
        target_weeks=int(w["target_timeline_weeks"]),
    )

    dossier_summaries = []
    for item in state["dossiers"]:
        tco = item["tco_metrics"]
        comp = item["compliance_metrics"]
        mig = item["migration_metrics"]
        dos = item["dossier"]
        dossier_summaries.append(
            f"- {item['strategy_id']}: Verdict={dos['fit_verdict']} | TCO=${tco['total_3yr_tco_usd']:,} "
            f"(Savings=${tco['net_3yr_savings_usd']:,}, ROI={tco['roi_pct']}%, Payback={tco['payback_months']}mo, "
            f"{tco['timeline_weeks']}w) | Comp={comp['compliance_score']}/100 Blockers={comp['blockers'] or 'None'} | "
            f"Mig={mig['migration_readiness_score']}/100 | Pitch={dos['executive_pitch']}"
        )

    revision_note = ""
    if revisions > 0 and state.get("audit"):
        revision_note = (
            f"\nREVISION #{revisions} AUDIT FIX: {state['audit'].get('required_fix', '')} "
            f"Findings: {state['audit'].get('findings', [])}"
        )

    synth_llm = get_groq_model(temperature=0.0, max_tokens=750, reasoning_effort="low").with_structured_output(
        ExecutiveSynthesis
    )
    compact_scores = [
        {
            "id": r["strategy_id"],
            "score": r["weighted_score"],
            "tco": r["total_3yr_tco_usd"],
            "weeks": r["timeline_weeks"],
            "budget_ok": r["within_budget"],
            "time_ok": r["within_timeline"],
        }
        for r in scorecard
    ]
    synthesis = synth_llm.invoke(
        "Synthesize the 3 dossiers and verified scorecard into ExecutiveSynthesis.\n"
        f"Client: {w['organization_name']} | Budget=${w['budget_3yr_ceiling_usd']:,.0f}, Target={w['target_timeline_weeks']}w, "
        f"Compliance={w['compliance_frameworks']}, AirGap={w['air_gapped_required']}\n"
        f"Scorecard (sorted): {compact_scores}\n"
        "Dossiers:\n" + "\n".join(dossier_summaries) + revision_note
    )

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "scorecard": scorecard,
        "synthesis": synthesis.model_dump(),
        "trace": [
            {
                "stage": f"3. Executive Synthesizer (v{revisions + 1})",
                "agent": "Decision Matrix Maker",
                "duration_sec": elapsed,
                "summary": (
                    f"Recommended: {STRATEGY_CATALOG[synthesis.recommended_strategy_id]['short_name']} "
                    f"(Runner-up: {STRATEGY_CATALOG[synthesis.runner_up_strategy_id]['short_name']})"
                ),
            }
        ],
    }


def auditor(state: EngineState) -> Dict[str, Any]:
    """Level 4 Checker: Independently verifies budget, timeline, compliance, and numeric consistency."""
    t0 = time.perf_counter()
    w = state["workload"]
    syn = state["synthesis"]
    scorecard = state["scorecard"]
    revisions = state.get("revisions", 0)

    auditor_llm = get_groq_model(temperature=0.0, max_tokens=350, reasoning_effort="low").with_structured_output(
        AuditVerdict
    )
    compact_scores = [
        {"id": r["strategy_id"], "score": r["weighted_score"], "tco": r["total_3yr_tco_usd"], "wks": r["timeline_weeks"]}
        for r in scorecard
    ]
    verdict = auditor_llm.invoke(
        "Audit ExecutiveSynthesis against constraints & scorecard. Pass if accurate and transparent on trade-offs; "
        "fail ONLY on factual mismatch or ignored air-gap/compliance blocker.\n"
        f"Constraints: Budget=${w['budget_3yr_ceiling_usd']:,.0f}, Target={w['target_timeline_weeks']}w, "
        f"Compliance={w['compliance_frameworks']}, AirGap={w['air_gapped_required']}\n"
        f"Scorecard: {compact_scores}\n"
        f"Winner={syn['recommended_strategy_id']} | Headline={syn['headline']} | Summary={syn['executive_summary']}"
    )

    elapsed = round(time.perf_counter() - t0, 2)
    next_rev = revisions if verdict.passed else revisions + 1
    status_label = "PASS" if verdict.passed else "REVISION REQUESTED"

    return {
        "audit": verdict.model_dump(),
        "revisions": next_rev,
        "trace": [
            {
                "stage": f"4. Maker-Checker Auditor (Pass {revisions + 1})",
                "agent": "FinOps & Compliance Auditor",
                "duration_sec": elapsed,
                "summary": f"{status_label} (Quality: {verdict.quality_score}/100) — {verdict.required_fix}",
            }
        ],
    }


def route_after_audit(state: EngineState) -> str:
    """Conditional edge: stop if audit passed or revision cap reached; otherwise loop back to synthesizer."""
    if state["audit"]["passed"]:
        return "done"
    if state["revisions"] > MAX_REVISIONS:
        return "done"
    return "revise"


# ---------------------------------------------------------------------------
# Compile the Multi-Agent Graph
# ---------------------------------------------------------------------------
def build_modernization_graph():
    builder = StateGraph(EngineState)
    builder.add_node("intake_router", intake_router)
    builder.add_node("strategy_specialist", strategy_specialist)
    builder.add_node("synthesizer", synthesizer)
    builder.add_node("auditor", auditor)

    builder.add_edge(START, "intake_router")
    builder.add_conditional_edges("intake_router", fan_out_specialists, ["strategy_specialist"])
    builder.add_edge("strategy_specialist", "synthesizer")
    builder.add_edge("synthesizer", "auditor")
    builder.add_conditional_edges(
        "auditor",
        route_after_audit,
        {"revise": "synthesizer", "done": END},
    )
    return builder.compile()


MODERNIZATION_GRAPH = build_modernization_graph()


def run_modernization_analysis(workload: WorkloadInput) -> Dict[str, Any]:
    """Execute the full multi-agent Private Cloud Modernization Comparison Engine."""
    t_start = time.perf_counter()
    initial_state: EngineState = {
        "workload": workload.model_dump(),
        "routing": {},
        "weights": {},
        "candidate_strategies": [],
        "dossiers": [],
        "scorecard": [],
        "synthesis": {},
        "audit": {},
        "revisions": 0,
        "trace": [],
    }
    final_state = MODERNIZATION_GRAPH.invoke(initial_state)
    final_state["total_wall_clock_sec"] = round(time.perf_counter() - t_start, 2)
    final_state["model_id"] = GROQ_MODEL
    return final_state
