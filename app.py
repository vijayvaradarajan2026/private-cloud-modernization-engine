"""
Streamlit App: Private Cloud Modernization Strategy Comparison Engine
Powered by LangGraph Multi-Agent Architecture + Groq (openai/gpt-oss-120b)
"""

from __future__ import annotations

import json
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from llm_config import GROQ_MODEL, resolve_groq_api_key
from modernization_engine import WorkloadInput, run_modernization_analysis
from tools_private_cloud import STRATEGY_CATALOG

st.set_page_config(
    page_title="Private Cloud Modernization Strategy Engine",
    page_icon="☁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .hero-card {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 60%, #0C4A6E 100%);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 14px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 0.35rem 0;
    }
    .hero-sub {
        color: #CBD5E1;
        font-size: 0.96rem;
        margin: 0;
    }
    .pill {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.45rem;
        margin-top: 0.55rem;
        background: rgba(56, 189, 248, 0.14);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #7DD3FC;
    }
    .winner-banner {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.16), rgba(14, 165, 233, 0.12));
        border: 1px solid rgba(16, 185, 129, 0.45);
        border-radius: 12px;
        padding: 1.15rem 1.35rem;
        margin-bottom: 1rem;
    }
    .audit-pass {
        background: rgba(16, 185, 129, 0.12);
        border-left: 4px solid #10B981;
        padding: 0.85rem 1rem;
        border-radius: 6px;
    }
    .audit-warn {
        background: rgba(245, 158, 11, 0.12);
        border-left: 4px solid #F59E0B;
        padding: 0.85rem 1rem;
        border-radius: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Presets for Quick Testing & Executive Demos
# ---------------------------------------------------------------------------
PRESETS = {
    "RBI Sovereign Banking Core (Air-Gapped)": {
        "organization_name": "Meridian Sovereign Bank",
        "industry": "Banking & Financial Services",
        "primary_driver": "VMware renewal jumped 2.8x; need RBI-compliant sovereign private cloud modernization with zero external data egress and predictable 3-year TCO.",
        "current_platform": "VMware vSphere 7 + 3-Tier FC SAN",
        "vm_count": 340,
        "total_vcpus": 2600,
        "ram_tb": 14.0,
        "storage_tb": 210.0,
        "current_annual_spend_usd": 1550000,
        "budget_3yr_ceiling_usd": 3900000,
        "target_timeline_weeks": 28,
        "compliance_frameworks": "RBI, DPDP, ISO27001, PCI-DSS",
        "air_gapped_required": True,
        "has_legacy_db_pinning": True,
        "max_downtime_hours": 1.5,
        "hybrid_stateless_pct": 15,
        "ai_gpu_priority": "Medium - Fraud scoring & private RAG enclave",
    },
    "Broadcom / VMware Renewal Shock (Manufacturing)": {
        "organization_name": "Apex Precision Industries",
        "industry": "Global Manufacturing & ERP",
        "primary_driver": "Escaping a 3.1x hypervisor licensing renewal quote across 500 VMs while consolidating aging SAN hardware under tight CapEx limits.",
        "current_platform": "VMware ESXi 7 + Legacy iSCSI SAN",
        "vm_count": 500,
        "total_vcpus": 3600,
        "ram_tb": 18.0,
        "storage_tb": 280.0,
        "current_annual_spend_usd": 1900000,
        "budget_3yr_ceiling_usd": 4500000,
        "target_timeline_weeks": 26,
        "compliance_frameworks": "ISO27001, SOC2",
        "air_gapped_required": False,
        "has_legacy_db_pinning": True,
        "max_downtime_hours": 4.0,
        "hybrid_stateless_pct": 30,
        "ai_gpu_priority": "Low - Predictive maintenance coming in Year 2",
    },
    "AI/GPU & Cloud-Native Platform Pivot (HealthTech)": {
        "organization_name": "Vanguard Clinical Genomics",
        "industry": "Healthcare & Life Sciences",
        "primary_driver": "Modernize monolithic VMs toward Kubernetes/GitOps and private GPU AI inference while keeping HIPAA patient genomics on-prem.",
        "current_platform": "VMware vSphere + Siloed Bare-Metal Linux",
        "vm_count": 220,
        "total_vcpus": 1900,
        "ram_tb": 10.0,
        "storage_tb": 320.0,
        "current_annual_spend_usd": 1250000,
        "budget_3yr_ceiling_usd": 3600000,
        "target_timeline_weeks": 34,
        "compliance_frameworks": "HIPAA, SOC2, ISO27001",
        "air_gapped_required": False,
        "has_legacy_db_pinning": False,
        "max_downtime_hours": 3.0,
        "hybrid_stateless_pct": 40,
        "ai_gpu_priority": "High - Immediate private LLM/genomics pipelines",
    },
    "Hybrid Strangler Modernization (Enterprise Retail)": {
        "organization_name": "Kaveri OmniCommerce",
        "industry": "Retail & E-Commerce",
        "primary_driver": "Keep PCI-DSS payment/inventory core on modernized private cloud while bursting seasonal storefront microservices elastically.",
        "current_platform": "OpenStack Legacy + VMware Hybrid",
        "vm_count": 410,
        "total_vcpus": 3000,
        "ram_tb": 15.0,
        "storage_tb": 190.0,
        "current_annual_spend_usd": 1650000,
        "budget_3yr_ceiling_usd": 4200000,
        "target_timeline_weeks": 30,
        "compliance_frameworks": "PCI-DSS, DPDP, ISO27001",
        "air_gapped_required": False,
        "has_legacy_db_pinning": True,
        "max_downtime_hours": 1.0,
        "hybrid_stateless_pct": 45,
        "ai_gpu_priority": "High - Real-time personalization & vector search",
    },
}


# ---------------------------------------------------------------------------
# Helper Formatters & Report Builder
# ---------------------------------------------------------------------------
def format_usd(value: float) -> str:
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:,.2f}M"
    return f"${value:,.0f}"


def build_markdown_report(result: dict) -> str:
    w = result["workload"]
    r = result["routing"]
    s = result["synthesis"]
    a = result["audit"]
    weights = result["weights"]
    scorecard = result["scorecard"]

    winner_name = STRATEGY_CATALOG[s["recommended_strategy_id"]]["name"]
    runner_name = STRATEGY_CATALOG[s["runner_up_strategy_id"]]["name"]

    lines = [
        f"# Private Cloud Modernization Strategy Report — {w['organization_name']}",
        "",
        f"**Model:** `{result['model_id']}` via Groq | **Runtime:** {result['total_wall_clock_sec']}s",
        f"**Archetype:** `{r['archetype']}` — {r['archetype_rationale']}",
        f"**Decision Weights:** Cost {weights['cost']}% | Speed {weights['speed']}% | Risk/Compliance {weights['risk']}% | Portability/AI {weights['portability']}%",
        "",
        "## Executive Recommendation",
        f"**Primary Strategy:** {winner_name}",
        f"**Runner-Up:** {runner_name}",
        f"**Headline:** {s['headline']}",
        "",
        s["executive_summary"],
        "",
        "### Why the Winner Wins",
        *[f"- {item}" for item in s["why_winner_wins"]],
        "",
        f"### When to Pick Runner-Up\n{s['when_to_pick_runner_up']}",
        "",
        "## Normalized Comparison Matrix",
        "| Strategy | Weighted Score | 3-Yr TCO | 3-Yr Net Savings | ROI | Payback | Timeline | Nodes |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in scorecard:
        lines.append(
            f"| {row['short_name']} | {row['weighted_score']} | ${row['total_3yr_tco_usd']:,} | "
            f"${row['net_3yr_savings_usd']:,} | {row['roi_pct']}% | {row['payback_months']} mo | "
            f"{row['timeline_weeks']} wks | {row['node_count']} |"
        )

    lines.extend(
        [
            "",
            "## Phased Execution Roadmap",
            *[f"- {phase}" for phase in s["phased_roadmap"]],
            "",
            "## Critical Engineering & FinOps Mitigations",
            *[f"- {m}" for m in s["critical_mitigations"]],
            "",
            "## Maker-Checker Audit Verdict",
            f"- **Status:** {'PASSED' if a['passed'] else 'FLAGGED'} (Quality Score: {a['quality_score']}/100)",
            f"- **Note:** {a['required_fix']}",
            *[f"- Check: {f}" for f in a["findings"]],
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Hero Banner
# ---------------------------------------------------------------------------
api_ready = bool(resolve_groq_api_key())

st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-title">☁️ Private Cloud Modernization Strategy Comparison Engine</div>
        <p class="hero-sub">
            Multi-Agent Decision Architecture combining <b>Router-Specialist</b>, <b>Parallel Orchestrator-Worker</b>,
            and <b>Maker-Checker Reflection</b> loops grounded in deterministic FinOps, Compliance &amp; Migration tools.
        </p>
        <div>
            <span class="pill">LLM: Groq · {GROQ_MODEL}</span>
            <span class="pill">LangGraph: Router + 3x Parallel Tool Agents + Auditor</span>
            <span class="pill">API Status: {"Connected" if api_ready else "Missing GROQ_API_KEY"}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not api_ready:
    st.error(
        "GROQ_API_KEY was not found. Add it to `.streamlit/secrets.toml` (local) or "
        "Streamlit Community Cloud App Secrets before running the multi-agent engine."
    )


# ---------------------------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Workload & Constraints")
    preset_name = st.selectbox("Load Enterprise Preset", list(PRESETS.keys()))
    p = PRESETS[preset_name]

    with st.form("workload_form"):
        org_name = st.text_input("Organization Name", value=p["organization_name"])
        industry = st.text_input("Industry Sector", value=p["industry"])
        primary_driver = st.text_area("Primary Modernization Driver", value=p["primary_driver"], height=90)
        current_platform = st.text_input("Current Private Cloud Stack", value=p["current_platform"])

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            vm_count = st.number_input("Total VMs", min_value=20, max_value=10000, value=int(p["vm_count"]), step=20)
            ram_tb = st.number_input("Total RAM (TB)", min_value=1.0, max_value=500.0, value=float(p["ram_tb"]), step=1.0)
        with col_s2:
            total_vcpus = st.number_input("Total vCPUs", min_value=80, max_value=100000, value=int(p["total_vcpus"]), step=100)
            storage_tb = st.number_input("Storage (TB)", min_value=10.0, max_value=5000.0, value=float(p["storage_tb"]), step=10.0)

        col_f1, col_f2 = st.columns(2)
        with col_f1:
            current_spend = st.number_input(
                "Current Annual Spend ($)",
                min_value=100000,
                max_value=50000000,
                value=int(p["current_annual_spend_usd"]),
                step=50000,
            )
        with col_f2:
            budget_ceiling = st.number_input(
                "3-Yr Budget Ceiling ($)",
                min_value=250000,
                max_value=150000000,
                value=int(p["budget_3yr_ceiling_usd"]),
                step=100000,
            )

        col_t1, col_t2 = st.columns(2)
        with col_t1:
            target_weeks = st.number_input("Target Timeline (Wks)", min_value=8, max_value=156, value=int(p["target_timeline_weeks"]), step=2)
        with col_t2:
            max_downtime = st.number_input("Max Cutover Window (Hrs)", min_value=0.0, max_value=72.0, value=float(p["max_downtime_hours"]), step=0.5)

        compliance_frameworks = st.text_input("Compliance Frameworks", value=p["compliance_frameworks"])
        ai_gpu_priority = st.text_input("AI / GPU Priority", value=p["ai_gpu_priority"])
        hybrid_stateless_pct = st.slider("Stateless Workload % (Cloud-Burst Eligible)", 0, 80, int(p["hybrid_stateless_pct"]))

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            air_gapped = st.checkbox("Air-Gapped Required", value=bool(p["air_gapped_required"]))
        with col_b2:
            db_pinning = st.checkbox("Oracle/SQL Core Pinning", value=bool(p["has_legacy_db_pinning"]))

        submitted = st.form_submit_button("Run Multi-Agent Comparison", type="primary", use_container_width=True)


# ---------------------------------------------------------------------------
# Execute Multi-Agent Graph
# ---------------------------------------------------------------------------
if submitted:
    if not api_ready:
        st.stop()
    workload_obj = WorkloadInput(
        organization_name=org_name,
        industry=industry,
        primary_driver=primary_driver,
        current_platform=current_platform,
        vm_count=int(vm_count),
        total_vcpus=int(total_vcpus),
        ram_tb=float(ram_tb),
        storage_tb=float(storage_tb),
        current_annual_spend_usd=float(current_spend),
        budget_3yr_ceiling_usd=float(budget_ceiling),
        target_timeline_weeks=int(target_weeks),
        compliance_frameworks=compliance_frameworks,
        air_gapped_required=bool(air_gapped),
        has_legacy_db_pinning=bool(db_pinning),
        max_downtime_hours=float(max_downtime),
        hybrid_stateless_pct=int(hybrid_stateless_pct),
        ai_gpu_priority=ai_gpu_priority,
    )
    with st.status("Executing 4-Stage Multi-Agent Engine on Groq (openai/gpt-oss-120b)...", expanded=True) as status:
        st.write("Stage 1: Intake Router profiling workload & selecting 3 competing pathways...")
        st.write("Stage 2: Orchestrator fanning out 3 parallel Tool-Equipped Specialists...")
        st.write("Stage 3 & 4: Decision Matrix Maker synthesizing & Auditor checking constraints...")
        result = run_modernization_analysis(workload_obj)
        st.session_state["last_result"] = result
        status.update(
            label=f"Analysis complete in {result['total_wall_clock_sec']}s — Audit: {'PASSED' if result['audit']['passed'] else 'COMPLETED WITH NOTES'}",
            state="complete",
            expanded=False,
        )


# ---------------------------------------------------------------------------
# Pre-Run Landing View vs Results Dashboard
# ---------------------------------------------------------------------------
if "last_result" not in st.session_state:
    st.info("Configure your Private Cloud workload on the left (or pick an enterprise preset) and click **Run Multi-Agent Comparison**.")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("1. Router + Dynamic Weighting")
        st.write(
            "Profiles licensing shock, regulatory posture, and scale to select the 3 most relevant "
            "competing modernization strategies and custom decision weights."
        )
    with c2:
        st.subheader("2. Parallel Tool Specialists")
        st.write(
            "LangGraph `Send` dispatches 3 isolated ReAct agents concurrently—each running deterministic "
            "FinOps TCO, Compliance Sovereignty, and Migration Risk tools."
        )
    with c3:
        st.subheader("3. Maker-Checker Audit Loop")
        st.write(
            "An independent FinOps & Compliance Auditor verifies budget ceilings, air-gap constraints, "
            "and TCO consistency before finalizing the executive dossier."
        )

    st.subheader("Candidate Private Cloud Strategies in Catalog")
    catalog_rows = [
        {
            "ID": sid,
            "Strategy": spec["name"],
            "Category": spec["category"],
            "License $/Core/Yr": f"${spec['annual_license_per_core_usd']}",
            "Portability (0-100)": spec["lock_in_score"],
            "AI Readiness": spec["ai_readiness"],
            "Summary": spec["summary"],
        }
        for sid, spec in STRATEGY_CATALOG.items()
    ]
    st.dataframe(pd.DataFrame(catalog_rows), use_container_width=True, hide_index=True)
    st.stop()


# ---------------------------------------------------------------------------
# Render Results
# ---------------------------------------------------------------------------
res = st.session_state["last_result"]
w = res["workload"]
routing = res["routing"]
weights = res["weights"]
scorecard = res["scorecard"]
synthesis = res["synthesis"]
audit = res["audit"]
dossiers_by_id = {d["strategy_id"]: d for d in res["dossiers"]}

winner_id = synthesis["recommended_strategy_id"]
winner_row = next((r for r in scorecard if r["strategy_id"] == winner_id), scorecard[0])
winner_spec = STRATEGY_CATALOG[winner_id]

tab_exec, tab_specialists, tab_trace, tab_export = st.tabs(
    [
        "Executive Decision & TCO",
        "Parallel Specialist Dossiers",
        "Multi-Agent Trace & Audit",
        "Export Report",
    ]
)

# ======================== TAB 1: EXECUTIVE DECISION ========================
with tab_exec:
    st.markdown(
        f"""
        <div class="winner-banner">
            <div style="font-size:0.82rem; color:#6EE7B7; font-weight:700; letter-spacing:0.06em;">
                RECOMMENDED MODERNIZATION PATHWAY · ARCHETYPE: {routing['archetype'].upper()}
            </div>
            <div style="font-size:1.4rem; font-weight:700; color:#F8FAFC; margin:0.2rem 0;">
                {winner_spec['name']}
            </div>
            <div style="color:#E2E8F0; font-size:0.98rem;">{synthesis['headline']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Weighted Score", f"{winner_row['weighted_score']} / 100", f"Rank #1 of {len(scorecard)}")
    k2.metric("3-Year TCO", format_usd(winner_row["total_3yr_tco_usd"]), f"Saves {format_usd(winner_row['net_3yr_savings_usd'])}")
    k3.metric("3-Year ROI / Payback", f"{winner_row['roi_pct']}%", f"{winner_row['payback_months']} mo payback")
    k4.metric("Migration Timeline", f"{winner_row['timeline_weeks']} wks", f"{winner_row['node_count']} HCI/Cloud nodes")
    k5.metric("Audit Quality", f"{audit['quality_score']} / 100", "PASSED" if audit["passed"] else "REVISED")

    st.markdown("### Executive Summary")
    st.write(synthesis["executive_summary"])

    # Charts Row
    ch_col1, ch_col2 = st.columns(2)

    with ch_col1:
        st.markdown("#### 3-Year TCO Component Breakdown vs. Status Quo")
        ordered_ids = [r["strategy_id"] for r in scorecard]
        labels = [dossiers_by_id[sid]["tco_metrics"]["short_name"] for sid in ordered_ids]
        capex_vals = [dossiers_by_id[sid]["tco_metrics"]["hw_capex_usd"] for sid in ordered_ids]
        lic_vals = [dossiers_by_id[sid]["tco_metrics"]["three_yr_license_usd"] for sid in ordered_ids]
        ops_vals = [dossiers_by_id[sid]["tco_metrics"]["three_yr_ops_usd"] for sid in ordered_ids]
        mig_vals = [
            dossiers_by_id[sid]["tco_metrics"]["migration_services_usd"]
            + dossiers_by_id[sid]["tco_metrics"]["parallel_run_cost_usd"]
            for sid in ordered_ids
        ]
        status_quo_val = dossiers_by_id[ordered_ids[0]]["tco_metrics"]["status_quo_3yr_tco_usd"]

        fig_tco = go.Figure()
        fig_tco.add_bar(name="Hardware CapEx", x=labels, y=capex_vals, marker_color="#38BDF8")
        fig_tco.add_bar(name="3-Yr Licensing", x=labels, y=lic_vals, marker_color="#818CF8")
        fig_tco.add_bar(name="3-Yr Operations", x=labels, y=ops_vals, marker_color="#34D399")
        fig_tco.add_bar(name="Migration + Overlap", x=labels, y=mig_vals, marker_color="#FBBF24")
        fig_tco.add_hline(
            y=status_quo_val,
            line_dash="dash",
            line_color="#F87171",
            annotation_text=f"Status Quo 3-Yr: {format_usd(status_quo_val)}",
            annotation_position="top right",
        )
        fig_tco.add_hline(
            y=float(w["budget_3yr_ceiling_usd"]),
            line_dash="dot",
            line_color="#A7F3D0",
            annotation_text=f"Budget Ceiling: {format_usd(w['budget_3yr_ceiling_usd'])}",
            annotation_position="bottom right",
        )
        fig_tco.update_layout(
            barmode="stack",
            template="plotly_dark",
            height=380,
            margin=dict(l=20, r=20, t=30, b=20),
            yaxis_title="USD ($)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_tco, use_container_width=True)

    with ch_col2:
        st.markdown("#### Multi-Dimensional Fit Radar (0–100)")
        categories = ["Cost Efficiency", "Migration Speed", "Risk & Compliance", "Portability & AI", "Cost Efficiency"]
        palette = ["#10B981", "#38BDF8", "#F59E0B"]
        fig_radar = go.Figure()
        for idx, row in enumerate(scorecard):
            vals = [
                row["cost_score"],
                row["speed_score"],
                row["risk_compliance_score"],
                row["portability_ai_score"],
                row["cost_score"],
            ]
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=vals,
                    theta=categories,
                    fill="toself",
                    name=row["short_name"],
                    line=dict(color=palette[idx % len(palette)], width=2.5),
                )
            )
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            template="plotly_dark",
            height=380,
            margin=dict(l=30, r=30, t=30, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    st.markdown("#### Side-by-Side Comparison Matrix")
    df_matrix = pd.DataFrame(
        [
            {
                "Strategy": r["short_name"],
                "Fit Verdict": r["fit_verdict"],
                "Weighted Score": r["weighted_score"],
                "3-Yr TCO": f"${r['total_3yr_tco_usd']:,}",
                "3-Yr Net Savings": f"${r['net_3yr_savings_usd']:,}",
                "ROI %": f"{r['roi_pct']}%",
                "Payback": f"{r['payback_months']} mo",
                "Timeline": f"{r['timeline_weeks']} wks",
                "Nodes": r["node_count"],
                "Budget Fit": "Yes" if r["within_budget"] else "Over",
                "Timeline Fit": "Yes" if r["within_timeline"] else "Over",
            }
            for r in scorecard
        ]
    )
    st.dataframe(df_matrix, use_container_width=True, hide_index=True)

    col_w1, col_w2 = st.columns(2)
    with col_w1:
        st.markdown("#### Why the Winner Wins")
        for item in synthesis["why_winner_wins"]:
            st.markdown(f"- {item}")
        st.markdown("#### When to Pick Runner-Up")
        st.info(f"**{STRATEGY_CATALOG[synthesis['runner_up_strategy_id']]['short_name']}**: {synthesis['when_to_pick_runner_up']}")

    with col_w2:
        st.markdown("#### Phased Execution Roadmap")
        for step in synthesis["phased_roadmap"]:
            st.markdown(f"- {step}")
        st.markdown("#### Critical Engineering & FinOps Mitigations")
        for mit in synthesis["critical_mitigations"]:
            st.markdown(f"- {mit}")


# ======================== TAB 2: SPECIALIST DOSSIERS ========================
with tab_specialists:
    st.markdown("### Parallel Tool-Grounded Strategy Dossiers")
    st.caption(
        "Each specialist ran in an isolated LangGraph worker context via `Send`, invoking deterministic "
        "FinOps TCO, Compliance Sovereignty, and Migration Risk tools before writing its dossier."
    )

    cols = st.columns(len(scorecard))
    for col, row in zip(cols, scorecard):
        sid = row["strategy_id"]
        item = dossiers_by_id[sid]
        dos = item["dossier"]
        tco = item["tco_metrics"]
        comp = item["compliance_metrics"]
        mig = item["migration_metrics"]

        with col:
            badge = "🏆 #1" if sid == winner_id else "⚡ Candidate"
            st.markdown(f"#### {badge} {tco['short_name']}")
            st.caption(f"Fit: **{dos['fit_verdict']}** | Score: **{row['weighted_score']}**/100")
            st.write(dos["executive_pitch"])

            st.markdown("**Verified Tool Metrics**")
            st.markdown(
                f"- **3-Yr TCO:** ${tco['total_3yr_tco_usd']:,}\n"
                f"- **CapEx / License / Ops:** ${tco['hw_capex_usd']:,} / ${tco['three_yr_license_usd']:,} / ${tco['three_yr_ops_usd']:,}\n"
                f"- **Nodes / Cores:** {tco['node_count']} nodes ({tco['physical_cores_provisioned']} cores)\n"
                f"- **Compliance Score:** {comp['compliance_score']}/100\n"
                f"- **Migration Readiness:** {mig['migration_readiness_score']}/100 ({tco['timeline_weeks']} wks)"
            )

            if comp.get("blockers"):
                for b in comp["blockers"]:
                    st.error(f"Blocker: {b}")

            st.markdown("**Key Strengths**")
            for s_item in dos["key_strengths"]:
                st.markdown(f"- {s_item}")

            st.markdown("**Key Tradeoffs**")
            for t_item in dos["key_tradeoffs"]:
                st.markdown(f"- {t_item}")

            st.markdown("**Target Architecture Guidance**")
            st.info(dos["architecture_recommendation"])

            with st.expander("Tools Invoked & Raw Findings"):
                st.write("Tools:", item["tools_invoked"])
                st.write("Compliance Findings:", comp["findings"])
                st.write("Migration Risks:", mig["key_risks"])


# ======================== TAB 3: TRACE & AUDIT ========================
with tab_trace:
    st.markdown("### Multi-Agent Topology & Execution Telemetry")
    st.markdown(
        f"**Total Wall-Clock Runtime:** `{res['total_wall_clock_sec']}s` | "
        f"**Model:** `{res['model_id']}` | **Revision Cycles:** `{res['revisions']}`"
    )

    st.markdown("#### 1. Intake Router Output & Dynamic Decision Weights")
    r_col1, r_col2 = st.columns([2, 1])
    with r_col1:
        st.write(f"**Detected Archetype:** `{routing['archetype']}`")
        st.write(routing["archetype_rationale"])
    with r_col2:
        st.json(weights)

    st.markdown("#### 2. Maker-Checker Auditor Report")
    audit_cls = "audit-pass" if audit["passed"] else "audit-warn"
    st.markdown(
        f"""
        <div class="{audit_cls}">
            <b>Verdict:</b> {"PASSED" if audit["passed"] else "COMPLETED AT REVISION CAP"} &nbsp;|&nbsp;
            <b>Quality Score:</b> {audit["quality_score"]}/100<br/>
            <b>Audit Note:</b> {audit["required_fix"]}
        </div>
        """,
        unsafe_allow_html=True,
    )
    for f in audit["findings"]:
        st.markdown(f"- {f}")

    st.markdown("#### 3. Agent Execution Trace")
    df_trace = pd.DataFrame(res["trace"])
    st.dataframe(df_trace, use_container_width=True, hide_index=True)

    st.markdown("#### 4. LangGraph Architecture Flow")
    st.code(
        """
        START
          │
          ▼
        [1. intake_router]  ── Classifies archetype, sets weights, picks 3 strategies
          │
          ├─── Send ──► [2a. strategy_specialist #1] (TCO + Compliance + Migration tools)
          ├─── Send ──► [2b. strategy_specialist #2] (Parallel isolated ReAct execution)
          └─── Send ──► [2c. strategy_specialist #3] (Parallel isolated ReAct execution)
                          │
                          ▼
        [3. synthesizer (Maker)] ◄──── revise (if audit fails) ────┐
                          │                                        │
                          ▼                                        │
        [4. auditor (Checker)] ────────────────────────────────────┘
                          │
                        PASS / cap
                          ▼
                         END
        """,
        language="text",
    )


# ======================== TAB 4: EXPORT ========================
with tab_export:
    st.markdown("### Export Board-Ready Artifacts")
    md_report = build_markdown_report(res)
    json_payload = json.dumps(res, indent=2)

    e_col1, e_col2 = st.columns(2)
    with e_col1:
        st.download_button(
            label="Download Executive Report (.md)",
            data=md_report,
            file_name=f"{w['organization_name'].lower().replace(' ', '_')}_modernization_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with e_col2:
        st.download_button(
            label="Download Full Telemetry & Dossiers (.json)",
            data=json_payload,
            file_name=f"{w['organization_name'].lower().replace(' ', '_')}_modernization_data.json",
            mime="application/json",
            use_container_width=True,
        )

    with st.expander("Preview Markdown Report"):
        st.markdown(md_report)
