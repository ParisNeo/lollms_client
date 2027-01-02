# ── Logging Initialization (MUST be first) ───────────────────────────────────
# Configure per-module file routing with rolling rotation BEFORE any other imports
import ascii_colors as logging


def _install_quiet_default_log_level() -> None:
    """Silence the library's INFO-level chatter unless the host opts in.

    ``ascii_colors`` defaults to ``LogLevel.INFO`` (20). On a fresh interpreter we
    raise that to ``WARNING`` so lifecycle messages routed through ``info()`` do
    not pollute the host application's stdout/logs. If the host has already
    customised the level (any value other than the untouched INFO default), we
    respect it and do nothing — host applications can also call
    ``ASCIIColors.set_log_level(...)`` at any time afterwards to opt back in.
    """
    try:
        from ascii_colors import ASCIIColors, LogLevel

        if int(ASCIIColors._global_level) == int(LogLevel.INFO):
            ASCIIColors.set_log_level(LogLevel.WARNING)
    except Exception:
        # Logging configuration must never break package import.
        pass


_install_quiet_default_log_level()

# Now import the rest of the library
from lollms_client.lollms_core import LollmsClient, ELF_COMPLETION_FORMAT, LollmsBindingProfile, LollmsModelProfile
from lollms_client.lollms_types import MSG_TYPE
from lollms_client.lollms_discussion import LollmsDiscussion, LollmsDataManager, LollmsMessage
from lollms_client.lollms_memory import LollmsMemoryManager, MemoryConfig, FailureMemory
from lollms_client.lollms_personality.lollms_personality import (
    LollmsPersonality,
    Agent,
    AgentRole,
    RAGDataSource,
    CapabilityFlags,
    SkillsManager,
    SubAgentSpawner,
    ModelSwitcher,
    BindingToolsBuilder,
    ToolsManager
)
from lollms_client.lollms_personality.skill import Skill
from lollms_client.lollms_personality.handbag import Handbag
from lollms_client.security_profiles import (
    get_security_profile,
    list_security_profiles,
    apply_security_profile,
)
from lollms_client.lollms_utilities import PromptReshaper
from lollms_client.lollms_tools_binding import LollmsToolBinding, LollmsTOOLBindingManager
from lollms_client.lollms_llm_binding import LollmsLLMBinding, LollmsLLMBindingManager
from lollms_client.lollms_model_installer import (
    LocalModelInstaller,
    ModelEntry,
    ZooCapableMixin,
)
from lollms_client.lollms_tiered_memory import (
    TieredMemory,
    SCOPE_GLOBAL,
    SCOPE_PERSONALITY,
    SCOPE_PROJECT,
    PUMP_TAGS,
    PUMP_BOOST,
    parse_finding_tags,
    strip_finding_tags,
    build_finding_instructions,
    normalize_tag,
    normalize_tags,
    extract_hashtags,
    is_pumped,
)
from lollms_client.lollms_connection_binding import (
    LollmsConnectionBinding,
    LollmsConnectionBindingManager,
    ConnectionSendResult,
    ConnectionReceiveResult,
)
from lollms_client.lollms_bindings_utils import list_bindings, get_binding_desc


# ── Lazy-loaded workflow exports (PEP 562 to prevent circular import on package bootstrap) ──
_WORKFLOW_EXPORTS = {
    "Workflow",
    "WorkflowNode",
    "WorkflowEdge",
    "NodeType",
    "WorkflowStatus",
    "GuardType",
    "WorkflowContext",
    "WorkflowEngine",
    "GuardViolationError",
    "create_file_organizer_workflow",
    "create_dual_model_review_workflow",
}

# ── Lazy-loaded streaming STT exports (live transcription + self-correction) ──
_STREAMING_STT_EXPORTS = {
    "StreamingSTTSession",
    "StreamingSTTEvent",
    "transcribe_stream",
    "stream_transcribe_file",
    "pcm_to_wav_bytes",
    "binding_supports_native_streaming",
}


def __getattr__(name: str):
    if name in _STREAMING_STT_EXPORTS:
        from lollms_client.lollms_streaming_stt import (
            StreamingSTTSession,
            StreamingSTTEvent,
            transcribe_stream,
            stream_transcribe_file,
            pcm_to_wav_bytes,
            binding_supports_native_streaming,
        )
        streaming_map = {
            "StreamingSTTSession": StreamingSTTSession,
            "StreamingSTTEvent": StreamingSTTEvent,
            "transcribe_stream": transcribe_stream,
            "stream_transcribe_file": stream_transcribe_file,
            "pcm_to_wav_bytes": pcm_to_wav_bytes,
            "binding_supports_native_streaming": binding_supports_native_streaming,
        }
        for k, v in streaming_map.items():
            globals()[k] = v
        return streaming_map[name]
    if name in _WORKFLOW_EXPORTS:
        from lollms_client.lollms_workflow.workflow_types import (
            NodeType,
            WorkflowStatus,
            GuardType,
            WorkflowNode,
            WorkflowEdge,
            WorkflowContext,
            Workflow,
        )
        from lollms_client.lollms_workflow.workflow_engine import (
            WorkflowEngine,
            GuardViolationError,
            create_file_organizer_workflow,
            create_dual_model_review_workflow,
        )
        wf_map = {
            "NodeType": NodeType,
            "WorkflowStatus": WorkflowStatus,
            "GuardType": GuardType,
            "WorkflowNode": WorkflowNode,
            "WorkflowEdge": WorkflowEdge,
            "WorkflowContext": WorkflowContext,
            "Workflow": Workflow,
            "WorkflowEngine": WorkflowEngine,
            "GuardViolationError": GuardViolationError,
            "create_file_organizer_workflow": create_file_organizer_workflow,
            "create_dual_model_review_workflow": create_dual_model_review_workflow,
        }
        for k, v in wf_map.items():
            globals()[k] = v
        if name in wf_map:
            return wf_map[name]
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__():
    return sorted(
        list(globals().keys())
        + list(_WORKFLOW_EXPORTS)
        + list(_STREAMING_STT_EXPORTS)
    )


__version__ = "1.26.0"

__all__ = [
    "LollmsClient",
    "LollmsBindingProfile",
    "LollmsModelProfile",
    "ELF_COMPLETION_FORMAT",
    "MSG_TYPE",
    "LollmsDiscussion",
    "LollmsMessage",
    "LollmsPersonality",
    "Agent",
    "AgentRole",
    "RAGDataSource",
    "LollmsDataManager",
    "LollmsMemoryManager",
    "MemoryConfig",
    "FailureMemory",
    "PromptReshaper",
    "LollmsToolBinding",
    "LollmsConnectionBinding",
    "LollmsConnectionBindingManager",
    "ConnectionSendResult",
    "ConnectionReceiveResult",
    "LollmsLLMBinding",
    "LollmsLLMBindingManager",
    "LollmsTOOLBindingManager",
    "LocalModelInstaller",
    "ModelEntry",
    "ZooCapableMixin",
    "TieredMemory",
    "SCOPE_GLOBAL",
    "SCOPE_PERSONALITY",
    "SCOPE_PROJECT",
    "PUMP_TAGS",
    "PUMP_BOOST",
    "parse_finding_tags",
    "strip_finding_tags",
    "build_finding_instructions",
    "normalize_tag",
    "normalize_tags",
    "extract_hashtags",
    "is_pumped",
    "list_bindings",
    "get_binding_desc",
    "CapabilityFlags",
    "get_security_profile",
    "list_security_profiles",
    "apply_security_profile",
    "SkillsManager",
    "SubAgentSpawner",
    "ModelSwitcher",
    "BindingToolsBuilder",
    "ToolsManager",
    "Skill",
    "Handbag",
    "Workflow",
    "WorkflowNode",
    "WorkflowEdge",
    "NodeType",
    "WorkflowStatus",
    "GuardType",
    "WorkflowContext",
    "WorkflowEngine",
    "GuardViolationError",
    "create_file_organizer_workflow",
    "create_dual_model_review_workflow",
    "StreamingSTTSession",
    "StreamingSTTEvent",
    "transcribe_stream",
    "stream_transcribe_file",
    "pcm_to_wav_bytes",
    "binding_supports_native_streaming",
]