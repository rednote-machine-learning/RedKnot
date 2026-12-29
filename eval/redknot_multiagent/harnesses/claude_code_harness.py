"""Claude Code Multi-Agent Harness (SWE-Pro V2).

Supports both:
  1. Declarative 3-agent coding DAG (Explorer -> Implementer -> Reviewer) with explicit
     HackID registration, SSD lookahead prefetching, and cross-role KV reuse;
  2. Transparent Anthropic ``/v1/messages`` loopback proxy (``create_anthropic_proxy()``)
     for unmodified ``@anthropic-ai/claude-code`` CLI sessions (namespace ``hk_clau_*``).
"""
from __future__ import annotations

from typing import Any

from deepinfer.redknot.TransparentModule.base import AgentStepSpec, ArtifactSpec, BaseAgentAdapter
from deepinfer.redknot.TransparentModule.prefetch_proxy import HackIDPrefetchProxy


class ClaudeCodeHarness(BaseAgentAdapter):
    framework_name = "claude_code"
    dataset_name = "SWE-Pro V2"
    description = "Claude Code 3-agent coding harness (Explorer -> Implementer -> Reviewer) + Anthropic CLI proxy"

    @classmethod
    def sample_task(cls) -> dict[str, Any]:
        return {
            "task_id": "claude-code-sample-001",
            "issue": "Prevent silent truncation when streaming chunked JSON lines exceed 64KB.",
            "repo_context": (
                "# FILE: transport/jsonl_reader.py\n"
                "def read_lines(stream, buf_size=65536):\n"
                "    chunk = stream.read(buf_size)\n"
                "    return [line for line in chunk.splitlines() if line]\n\n"
                "# FILE: tests/test_jsonl_reader.py\n"
                "import io\n"
                "def test_short_lines():\n"
                "    assert read_lines(io.StringIO('a\\nb\\n')) == ['a', 'b']\n"
            ),
        }

    def build_workflow(self, task: dict[str, Any]) -> tuple[list[AgentStepSpec], dict[str, ArtifactSpec]]:
        issue = str(task.get("issue") or task.get("problem_statement") or task.get("question") or "")
        repo_context = str(task.get("repo_context") or task.get("context") or "")

        artifacts = {
            "repo_context": ArtifactSpec(
                name="repo_context",
                kind="repo",
                content=repo_context,
                metadata={"task_id": task.get("task_id", "")},
            ),
        }

        steps = [
            AgentStepSpec(
                step_id="explorer",
                role="CodebaseExplorer",
                system_prompt=(
                    "You are Claude Code's Explorer subagent. Read the repository files and localize "
                    "the defect with exact line references and call-site impact."
                ),
                user_prompt_template=(
                    "## Repository Context\n{repo_context}\n\n"
                    f"## Problem Statement\n{issue}\n\n"
                    "Summarize the exact fault location and invariants to preserve."
                ),
                publish_artifacts=("repo_context",),
                output_artifact_name="fault_localization",
                output_artifact_kind="note",
                estimated_cost=2.0,
                max_tokens=1024,
            ),
            AgentStepSpec(
                step_id="implementer",
                role="PatchImplementer",
                system_prompt=(
                    "You are Claude Code's Implementer subagent. Write a minimal, idiomatic patch "
                    "with unit test coverage for the reported defect."
                ),
                user_prompt_template=(
                    "## Repository Context\n{repo_context}\n\n"
                    "## Fault Localization\n{out_explorer}\n\n"
                    f"## Problem Statement\n{issue}\n\n"
                    "Provide the unified diff patch and new regression tests."
                ),
                depends_on=("explorer",),
                reuse_artifacts=("repo_context", "fault_localization"),
                output_artifact_name="candidate_patch",
                output_artifact_kind="diff",
                estimated_cost=3.0,
                max_tokens=1536,
            ),
            AgentStepSpec(
                step_id="reviewer",
                role="PatchReviewer",
                system_prompt=(
                    "You are Claude Code's Reviewer subagent. Verify the patch against the full "
                    "repository context for boundary conditions, memory safety, and backward compatibility."
                ),
                user_prompt_template=(
                    "## Repository Context\n{repo_context}\n\n"
                    "## Candidate Patch\n{out_implementer}\n\n"
                    f"## Problem Statement\n{issue}\n\n"
                    "Emit the final approved patch and verification checklist."
                ),
                depends_on=("implementer",),
                reuse_artifacts=("repo_context", "candidate_patch"),
                estimated_cost=2.0,
                max_tokens=1024,
            ),
        ]
        return steps, artifacts

    def create_anthropic_proxy(self, *, run_id: str) -> HackIDPrefetchProxy:
        """Create a transparent Anthropic /v1/messages HackID prefetch proxy for Claude Code CLI."""
        return HackIDPrefetchProxy(
            upstream_url=self.backend.endpoint,
            run_id=run_id,
            framework_kind="clau",
            model_name=self.backend.model,
            backend=self.backend,
        )

    @staticmethod
    def build_cli_env(proxy_port: int, *, model: str = "deepseek-v4.1-flash") -> dict[str, str]:
        """Environment variables to route stock ``claude`` CLI through ``HackIDPrefetchProxy``."""
        return {
            "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{int(proxy_port)}",
            "ANTHROPIC_API_KEY": "sk-redknot-local",
            "ANTHROPIC_MODEL": model,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        }
