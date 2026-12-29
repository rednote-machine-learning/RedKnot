"""Core Agent Harness primitives: HackID HashMap, SSD-HBM Prefetch, DAG Planner, and Proxy."""
from .base import AgentStepSpec, ArtifactSpec, BaseAgentAdapter, CompiledStepPlan, WorkflowDAG
from .hack_id_registry import HACK_ID_SCHEMA_VERSION, HackEntry, HackIDRegistry, make_hack_id
from .hack_kv_backend import RedKnotHackKVBackend, unique_preserve_order
from .message_unit_gateway import (
    MessageUnit,
    TransparentMessageKVGateway,
    derive_tenant_scope,
    extract_message_units,
)
from .prefetch_proxy import HackIDPrefetchProxy, extract_hack_ids
from .ssd_kv_cache import PrefetchTicket, SSDHBMKVCacheManager, tensor_dict_nbytes

__all__ = [
    "HACK_ID_SCHEMA_VERSION",
    "HackEntry",
    "HackIDRegistry",
    "make_hack_id",
    "PrefetchTicket",
    "SSDHBMKVCacheManager",
    "tensor_dict_nbytes",
    "RedKnotHackKVBackend",
    "unique_preserve_order",
    "ArtifactSpec",
    "AgentStepSpec",
    "CompiledStepPlan",
    "WorkflowDAG",
    "BaseAgentAdapter",
    "HackIDPrefetchProxy",
    "extract_hack_ids",
    "MessageUnit",
    "TransparentMessageKVGateway",
    "derive_tenant_scope",
    "extract_message_units",
]
