"""Registry of all 10 Technical-Report Multi-Agent Harnesses."""
from __future__ import annotations

from typing import Type

from deepinfer.redknot.TransparentModule.base import BaseAgentAdapter
from .autogen_harness import AutoGenHarness
from .camel_harness import CamelHarness
from .chatdev_harness import ChatDevHarness
from .chateval_harness import ChatEvalHarness
from .claude_code_harness import ClaudeCodeHarness
from .gpt_researcher_harness import GPTResearcherHarness
from .opencode_harness import OpenCodeHarness
from .pi_agent_harness import PiAgentHarness
from .repoqa_harness import RepoQAHarness
from .society_of_mind_harness import SocietyOfMindHarness

HARNESS_REGISTRY: dict[str, Type[BaseAgentAdapter]] = {
    "opencode": OpenCodeHarness,
    "claude_code": ClaudeCodeHarness,
    "pi_agent": PiAgentHarness,
    "chatdev": ChatDevHarness,
    "repoqa": RepoQAHarness,
    "gpt_researcher": GPTResearcherHarness,
    "autogen": AutoGenHarness,
    "chateval": ChatEvalHarness,
    "society_of_mind": SocietyOfMindHarness,
    "camel": CamelHarness,
}

# Friendly aliases
_ALIASES: dict[str, str] = {
    "pi": "pi_agent",
    "claude": "claude_code",
    "gptr": "gpt_researcher",
    "som": "society_of_mind",
}


def resolve_harness_name(name: str) -> str:
    key = str(name or "").strip().lower().replace("-", "_")
    key = _ALIASES.get(key, key)
    if key not in HARNESS_REGISTRY:
        available = ", ".join(sorted(HARNESS_REGISTRY))
        raise KeyError(f"Unknown agent harness {name!r}. Available: {available}")
    return key


def get_harness(name: str, **kwargs) -> BaseAgentAdapter:
    """Instantiate a registered multi-agent harness by name (or alias)."""
    cls = HARNESS_REGISTRY[resolve_harness_name(name)]
    return cls(**kwargs)


def list_harnesses() -> list[dict[str, str]]:
    """Return metadata for all 10 multi-agent harnesses in canonical report order."""
    return [
        {
            "name": name,
            "class": cls.__name__,
            "dataset": cls.dataset_name,
            "description": cls.description,
        }
        for name, cls in HARNESS_REGISTRY.items()
    ]


__all__ = [
    "HARNESS_REGISTRY",
    "resolve_harness_name",
    "get_harness",
    "list_harnesses",
    "OpenCodeHarness",
    "ClaudeCodeHarness",
    "PiAgentHarness",
    "ChatDevHarness",
    "RepoQAHarness",
    "GPTResearcherHarness",
    "AutoGenHarness",
    "ChatEvalHarness",
    "SocietyOfMindHarness",
    "CamelHarness",
]
