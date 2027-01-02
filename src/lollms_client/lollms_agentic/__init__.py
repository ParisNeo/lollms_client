
"""
lollms_agentic: Two-tier Orchestrator/Worker execution doctrine + Multi-Agent Collaboration.

The Orchestrator plans and verifies; it NEVER executes tools itself.
Workers run atomically through the SAME chat() engine with the full tool doctrine.

Exports:
    AgenticRunner      — entry point used by ChatMixin when agent mode is active.
    OrchestratorAgent  — planning + delegation + verification persona.
    WorkerAgent        — single atomic task executor.
    AgenticPlan        — serializable plan structure (steps + progress.md).
    build_spinoff_agent_tools — in-process sub-agent tool factory.
    parse_agent_tag / run_sub_agent — <agent> tag spawner for ChatMixin.

Multi-Agent Collaboration mode (model ranking + harness):
    ModelCapability / ModelRankingConfig — capability profiling + strategy config.
    build_ranking_config / reprocess_config / load_config / save_config /
    export_config / import_config / lookup_ctx_size — ranking lifecycle.
    FindingsIndex — id-indexed scouting findings handed to workers by reference.
    HarnessDecision / classify_prompt — router (direct | single_worker | orchestrator).
    MultiAgentHarness / build_harness — the routed execution engine.
"""

from .orchestrator import OrchestratorAgent, AgenticPlan
from .worker import WorkerAgent
from .runner import AgenticRunner
from .spinoff_tools import build_spinoff_agent_tools
from .sub_agent_spawner import parse_agent_tag, run_sub_agent
from .model_ranking import (
    ModelCapability,
    ModelRankingConfig,
    build_capabilities,
    build_ranking_config,
    rank_capabilities,
    load_config,
    save_config,
    export_config,
    import_config,
    reprocess_config,
    lookup_ctx_size,
)
from .harness import (
    SecurityAudit,
    SecurityAuditEntry,
    FindingsIndex,
    HarnessDecision,
    MultiAgentHarness,
    WorkerResult,
    classify_prompt,
    build_harness,
)

__all__ = [
    "OrchestratorAgent",
    "WorkerAgent",
    "AgenticRunner",
    "AgenticPlan",
    "build_spinoff_agent_tools",
    "parse_agent_tag",
    "run_sub_agent",
    # Multi-agent collaboration mode
    "ModelCapability",
    "ModelRankingConfig",
    "build_capabilities",
    "build_ranking_config",
    "rank_capabilities",
    "load_config",
    "save_config",
    "export_config",
    "import_config",
    "reprocess_config",
    "lookup_ctx_size",
    "FindingsIndex",
    "HarnessDecision",
    "MultiAgentHarness",
    "WorkerResult",
    "classify_prompt",
    "build_harness",
]
