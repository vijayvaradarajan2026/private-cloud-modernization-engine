"""
Deterministic domain tools for Private Cloud Modernization Strategy evaluation.

These tools ground the multi-agent specialists in realistic enterprise FinOps,
infrastructure sizing, sovereign compliance, and migration engineering math so
LLM agents never hallucinate TCO numbers or compliance capabilities.
"""

from __future__ import annotations

import json
from typing import Dict, Any
from langchain_core.tools import tool


STRATEGY_CATALOG: Dict[str, Dict[str, Any]] = {
    "hci_replatform": {
        "id": "hci_replatform",
        "name": "Next-Gen HCI Re-Platforming (Nutanix AHV / Cloud Platform)",
        "short_name": "Next-Gen HCI (AHV)",
        "category": "Private Cloud Re-Platform",
        "consolidation_ratio": 1.35,
        "capex_per_node_usd": 42000,
        "vcpus_per_node": 96,
        "ram_tb_per_node": 1.0,
        "usable_storage_tb_per_node": 45.0,
        "annual_license_per_core_usd": 195,
        "annual_ops_savings_pct": 0.28,
        "migration_cost_per_vm_usd": 650,
        "base_weeks": 10,
        "weeks_per_100_vms": 2.5,
        "lock_in_score": 58,  # 0-100 (higher = less lock-in / better portability)
        "ai_readiness": 72,
        "sovereignty_base": 92,
        "downtime_risk": "Low (automated V2V live/warm migration)",
        "skills_gap": "Low-Moderate (familiar virtualization ops + Prism control plane)",
        "summary": (
            "Eliminates legacy 3-tier SAN + VMware licensing spikes by consolidating "
            "onto hyperconverged nodes with built-in AHV hypervisor, unified storage, "
            "and automated VM conversion."
        ),
    },
    "openshift_virt_k8s": {
        "id": "openshift_virt_k8s",
        "name": "Unified Container & VM Platform (Red Hat OpenShift Virtualization)",
        "short_name": "OpenShift Virt + K8s",
        "category": "Cloud-Native Private Cloud",
        "consolidation_ratio": 1.25,
        "capex_per_node_usd": 48000,
        "vcpus_per_node": 96,
        "ram_tb_per_node": 1.0,
        "usable_storage_tb_per_node": 38.0,
        "annual_license_per_core_usd": 240,
        "annual_ops_savings_pct": 0.22,
        "migration_cost_per_vm_usd": 1350,
        "base_weeks": 16,
        "weeks_per_100_vms": 4.2,
        "lock_in_score": 88,
        "ai_readiness": 95,
        "sovereignty_base": 90,
        "downtime_risk": "Moderate (MTV migration + storage CSI & SDN cutover)",
        "skills_gap": "High (requires Kubernetes, GitOps, OVN-Kubernetes & SRE upskilling)",
        "summary": (
            "Runs legacy VMs (KubeVirt) and cloud-native containers side by side on bare-metal "
            "Kubernetes, unlocking GitOps, CI/CD, and private AI/GPU MLOps on-prem."
        ),
    },
    "openstack_sovereign": {
        "id": "openstack_sovereign",
        "name": "Open-Source Sovereign Cloud (OpenStack + Ceph + K8s)",
        "short_name": "Sovereign OpenStack",
        "category": "Open-Source Private Cloud",
        "consolidation_ratio": 1.20,
        "capex_per_node_usd": 36000,
        "vcpus_per_node": 96,
        "ram_tb_per_node": 1.0,
        "usable_storage_tb_per_node": 50.0,
        "annual_license_per_core_usd": 85,  # Enterprise support subscription only
        "annual_ops_savings_pct": 0.18,
        "migration_cost_per_vm_usd": 1150,
        "base_weeks": 18,
        "weeks_per_100_vms": 3.8,
        "lock_in_score": 95,
        "ai_readiness": 84,
        "sovereignty_base": 96,
        "downtime_risk": "Moderate-High (image conversion + Neutron networking redesign)",
        "skills_gap": "High (specialized OpenStack/Ceph platform engineering team required)",
        "summary": (
            "Maximizes vendor independence and sovereign control using upstream OpenStack "
            "and Ceph distributed storage with minimal per-core subscription fees."
        ),
    },
    "vmware_vcf_modernize": {
        "id": "vmware_vcf_modernize",
        "name": "In-Place VMware Cloud Foundation (VCF) Modernization",
        "short_name": "VMware VCF Modernize",
        "category": "Incumbent Evolution",
        "consolidation_ratio": 1.30,
        "capex_per_node_usd": 45000,
        "vcpus_per_node": 96,
        "ram_tb_per_node": 1.0,
        "usable_storage_tb_per_node": 42.0,
        "annual_license_per_core_usd": 350,
        "annual_ops_savings_pct": 0.20,
        "migration_cost_per_vm_usd": 350,
        "base_weeks": 8,
        "weeks_per_100_vms": 1.6,
        "lock_in_score": 28,
        "ai_readiness": 78,
        "sovereignty_base": 88,
        "downtime_risk": "Very Low (zero hypervisor change, vMotion & NSX continuity)",
        "skills_gap": "Minimal (existing vSphere admins retain full operational muscle)",
        "summary": (
            "Fastest, lowest-risk path using full-stack VCF automation (vSAN, NSX, Aria) "
            "at the cost of high recurring per-core subscription pricing and vendor lock-in."
        ),
    },
    "hybrid_strangler_burst": {
        "id": "hybrid_strangler_burst",
        "name": "Hybrid Sovereign Core + Stateless Cloud Burst (Strangler Pattern)",
        "short_name": "Hybrid Strangler Burst",
        "category": "Hybrid Modernization",
        "consolidation_ratio": 1.45,
        "capex_per_node_usd": 41000,
        "vcpus_per_node": 96,
        "ram_tb_per_node": 1.0,
        "usable_storage_tb_per_node": 40.0,
        "annual_license_per_core_usd": 175,
        "annual_ops_savings_pct": 0.30,
        "migration_cost_per_vm_usd": 1100,
        "base_weeks": 14,
        "weeks_per_100_vms": 3.4,
        "lock_in_score": 74,
        "ai_readiness": 90,
        "sovereignty_base": 89,
        "downtime_risk": "Moderate (requires dual-plane IAM, egress & latency guardrails)",
        "skills_gap": "Moderate-High (hybrid networking, FinOps & DevSecOps governance)",
        "summary": (
            "Keeps regulated databases and core IP on a modernized private cloud while "
            "refactoring customer-facing stateless tiers to elastic cloud/K8s endpoints."
        ),
    },
}


def compute_tco_metrics(
    strategy_id: str,
    vm_count: int,
    total_vcpus: int,
    ram_tb: float,
    storage_tb: float,
    current_annual_spend_usd: float,
    hybrid_stateless_pct: int = 25,
) -> Dict[str, Any]:
    """Pure deterministic FinOps and capacity sizing engine."""
    spec = STRATEGY_CATALOG[strategy_id]

    # Required physical nodes (taking the max across CPU, RAM, and storage with N+2 HA buffer)
    effective_vcpus = total_vcpus / spec["consolidation_ratio"]
    # Assume ~3.2 vCPU:pCPU overcommit on modern servers
    needed_physical_cores = max(32, int(round(effective_vcpus / 3.2)))
    nodes_cpu = -(-needed_physical_cores // spec["vcpus_per_node"])
    nodes_ram = -(-int(round(ram_tb * 100)) // int(spec["ram_tb_per_node"] * 100))
    nodes_storage = -(-int(round(storage_tb * 100)) // int(spec["usable_storage_tb_per_node"] * 100))
    node_count = max(4, nodes_cpu, nodes_ram, nodes_storage) + 2  # N+2 resiliency

    physical_cores_provisioned = node_count * spec["vcpus_per_node"]

    # Hardware CapEx (amortized in 3-yr view, plus 15% rack/network refresh)
    hw_capex = node_count * spec["capex_per_node_usd"] * 1.15

    # Licensing (annual * 3 years)
    annual_license = physical_cores_provisioned * spec["annual_license_per_core_usd"]
    three_yr_license = annual_license * 3

    # Operations, facilities, power & cooling (baseline ~38% of current spend minus strategy efficiency)
    baseline_ops = current_annual_spend_usd * 0.38
    annual_ops = baseline_ops * (1.0 - spec["annual_ops_savings_pct"])
    if strategy_id == "hybrid_strangler_burst":
        # Add variable public cloud burst OpEx for stateless tier
        annual_ops += (hybrid_stateless_pct / 100.0) * current_annual_spend_usd * 0.22
    three_yr_ops = annual_ops * 3

    # Migration & professional services + dual-run overlap (1.5 to 3.5 months)
    migration_services = vm_count * spec["migration_cost_per_vm_usd"]
    timeline_weeks = round(spec["base_weeks"] + (vm_count / 100.0) * spec["weeks_per_100_vms"], 1)
    overlap_months = min(4.0, max(1.0, timeline_weeks / 12.0))
    parallel_run_cost = (current_annual_spend_usd / 12.0) * 0.35 * overlap_months

    total_3yr_tco = hw_capex + three_yr_license + three_yr_ops + migration_services + parallel_run_cost
    status_quo_3yr = current_annual_spend_usd * 3.18  # includes modest 6% annual renewal inflation
    net_savings_3yr = status_quo_3yr - total_3yr_tco
    roi_pct = round((net_savings_3yr / max(1.0, hw_capex + migration_services)) * 100.0, 1)

    annual_run_rate_after = annual_license + annual_ops
    annual_run_rate_savings = max(1.0, current_annual_spend_usd - annual_run_rate_after)
    upfront_investment = hw_capex + migration_services + parallel_run_cost
    payback_months = round((upfront_investment / annual_run_rate_savings) * 12.0, 1)
    payback_months = min(60.0, max(6.0, payback_months))

    return {
        "strategy_id": strategy_id,
        "strategy_name": spec["name"],
        "short_name": spec["short_name"],
        "node_count": int(node_count),
        "physical_cores_provisioned": int(physical_cores_provisioned),
        "hw_capex_usd": round(hw_capex),
        "annual_license_usd": round(annual_license),
        "three_yr_license_usd": round(three_yr_license),
        "three_yr_ops_usd": round(three_yr_ops),
        "migration_services_usd": round(migration_services),
        "parallel_run_cost_usd": round(parallel_run_cost),
        "total_3yr_tco_usd": round(total_3yr_tco),
        "status_quo_3yr_tco_usd": round(status_quo_3yr),
        "net_3yr_savings_usd": round(net_savings_3yr),
        "roi_pct": roi_pct,
        "payback_months": payback_months,
        "timeline_weeks": timeline_weeks,
        "lock_in_freedom_score": spec["lock_in_score"],
        "ai_readiness_score": spec["ai_readiness"],
    }


def compute_compliance_metrics(
    strategy_id: str,
    compliance_frameworks: str,
    air_gapped_required: bool,
) -> Dict[str, Any]:
    """Deterministic compliance and sovereignty check."""
    spec = STRATEGY_CATALOG[strategy_id]
    frameworks = [f.strip().upper() for f in compliance_frameworks.split(",") if f.strip()]
    base = spec["sovereignty_base"]

    findings = []
    blockers = []

    if air_gapped_required:
        if strategy_id == "hybrid_strangler_burst":
            base -= 28
            blockers.append("Air-gap mandate conflicts with public cloud burst plane unless restricted to sovereign offline regions.")
        elif strategy_id == "vmware_vcf_modernize":
            base -= 4
            findings.append("Supports offline depot, though subscription licensing telemetry must be configured for disconnected mode.")
        else:
            base += 3
            findings.append("Full disconnected / air-gapped deployment supported natively.")

    if any(k in frameworks for k in ["RBI", "DPDP", "FEDRAMP", "SOVEREIGN"]):
        if strategy_id == "hybrid_strangler_burst":
            findings.append("Requires strict data-classification gateway so PII/financial ledgers never cross private enclave boundary.")
            base -= 6
        else:
            findings.append("All customer data and control planes remain strictly inside local sovereign data centers.")

    if any(k in frameworks for k in ["PCI-DSS", "HIPAA", "ISO27001"]):
        if strategy_id in ["openshift_virt_k8s", "vmware_vcf_modernize"]:
            findings.append("Native microsegmentation (OVN-K8s NetworkPolicy / NSX) simplifies PCI/HIPAA zone isolation.")
        elif strategy_id == "hci_replatform":
            findings.append("Built-in Flow microsegmentation and FIPS 140-3 KMS encryption satisfy audit controls.")
        else:
            findings.append("Requires third-party/Cilium SDN hardening and centralized vault audit logging.")

    score = max(35, min(99, base))
    return {
        "strategy_id": strategy_id,
        "compliance_score": score,
        "frameworks_checked": frameworks or ["General Enterprise Security"],
        "air_gapped_required": air_gapped_required,
        "findings": findings,
        "blockers": blockers,
    }


def compute_migration_risk(
    strategy_id: str,
    vm_count: int,
    has_legacy_db_pinning: bool,
    max_downtime_hours: float,
) -> Dict[str, Any]:
    """Deterministic migration complexity, licensing trap, and cutover risk check."""
    spec = STRATEGY_CATALOG[strategy_id]
    readiness = 85

    risks = []
    if has_legacy_db_pinning:
        if strategy_id in ["openshift_virt_k8s", "openstack_sovereign"]:
            readiness -= 12
            risks.append(
                "Oracle/SQL Server core-pinning requires dedicated host-affinity/CPU-pinning pools "
                "to prevent full-cluster licensing exposure."
            )
        elif strategy_id == "hci_replatform":
            readiness -= 6
            risks.append("Configure AHV VM-host affinity rules for Oracle/SQL clusters prior to migration.")
        else:
            risks.append("Existing DRS/host-affinity licensing boundaries carry over cleanly.")

    if max_downtime_hours <= 1.0 and strategy_id in ["openstack_sovereign", "openshift_virt_k8s"]:
        readiness -= 10
        risks.append(
            f"Strict {max_downtime_hours}h cutover window requires warm-migration staging and dual-IP DNS cutover orchestration."
        )

    if vm_count > 500 and strategy_id == "openstack_sovereign":
        readiness -= 8
        risks.append("Large fleet (>500 VMs) demands dedicated Ceph tuning and automated Terraform wave orchestration.")

    readiness = max(40, min(96, readiness))
    return {
        "strategy_id": strategy_id,
        "migration_readiness_score": readiness,
        "downtime_profile": spec["downtime_risk"],
        "skills_gap": spec["skills_gap"],
        "key_risks": risks or ["Standard wave-based cutover risk; manageable with pilot validation."],
    }


@tool
def calculate_private_cloud_tco(
    strategy_id: str,
    vm_count: int,
    total_vcpus: int,
    ram_tb: float,
    storage_tb: float,
    current_annual_spend_usd: float,
    hybrid_stateless_pct: int = 25,
) -> str:
    """
    Calculate deterministic 3-year TCO, node sizing, CapEx, licensing, migration cost,
    ROI percentage, payback period (months), and timeline (weeks) for a Private Cloud strategy.
    Valid strategy_id values: hci_replatform, openshift_virt_k8s, openstack_sovereign,
    vmware_vcf_modernize, hybrid_strangler_burst.
    """
    if strategy_id not in STRATEGY_CATALOG:
        return json.dumps({"error": f"Unknown strategy_id '{strategy_id}'. Valid: {list(STRATEGY_CATALOG.keys())}"})
    result = compute_tco_metrics(
        strategy_id=strategy_id,
        vm_count=vm_count,
        total_vcpus=total_vcpus,
        ram_tb=ram_tb,
        storage_tb=storage_tb,
        current_annual_spend_usd=current_annual_spend_usd,
        hybrid_stateless_pct=hybrid_stateless_pct,
    )
    return json.dumps(result, indent=2)


@tool
def evaluate_compliance_and_sovereignty(
    strategy_id: str,
    compliance_frameworks: str,
    air_gapped_required: bool,
) -> str:
    """
    Evaluate regulatory compliance, data residency, air-gap readiness, and microsegmentation
    for a Private Cloud modernization strategy.
    """
    if strategy_id not in STRATEGY_CATALOG:
        return json.dumps({"error": f"Unknown strategy_id '{strategy_id}'"})
    return json.dumps(
        compute_compliance_metrics(strategy_id, compliance_frameworks, air_gapped_required),
        indent=2,
    )


@tool
def assess_migration_and_ops_risk(
    strategy_id: str,
    vm_count: int,
    has_legacy_db_pinning: bool,
    max_downtime_hours: float,
) -> str:
    """
    Assess migration cutover risk, Oracle/SQL core-pinning licensing traps, downtime fit,
    and operational skills gap for a Private Cloud modernization strategy.
    """
    if strategy_id not in STRATEGY_CATALOG:
        return json.dumps({"error": f"Unknown strategy_id '{strategy_id}'"})
    return json.dumps(
        compute_migration_risk(strategy_id, vm_count, has_legacy_db_pinning, max_downtime_hours),
        indent=2,
    )
