"""OpenCode Multi-Agent Harness (SWE-Pro V2).

Workflow DAG (4 specialized agents sharing repository snapshot & diffs):
  explorer   (publishes: repo_context -> exploration_notes)
      |
      v
  builder    (reuses: repo_context, exploration_notes -> publishes: patch_diff; prefetches: repo_context)
      |
      v
  verifier   (reuses: repo_context, patch_diff -> publishes: verification_log; prefetches: repo_context, patch_diff)
      |
      v
  integrator (reuses: repo_context, patch_diff, verification_log -> final verified patch)

Also exposes ``create_cli_proxy()`` so stock OpenCode CLI sessions automatically gain
chunk-level HackID HashMap tracking and asynchronous SSD -> HBM lookahead prefetch.
"""
from __future__ import annotations

from typing import Any

from deepinfer.redknot.TransparentModule.base import AgentStepSpec, ArtifactSpec, BaseAgentAdapter
from deepinfer.redknot.TransparentModule.prefetch_proxy import HackIDPrefetchProxy


class OpenCodeHarness(BaseAgentAdapter):
    framework_name = "opencode"
    dataset_name = "SWE-Pro V2"
    description = "OpenCode 4-agent coding workflow (Explorer -> Builder -> Verifier -> Integrator) + CLI proxy"

    @classmethod
    def sample_task(cls) -> dict[str, Any]:
        return {
            "task_id": "swe-pro-sample-001",
            "issue": "Fix race condition in cache invalidation when concurrent readers evict expired entries.",
            "repo_context": (
                "# FILE: cache/store.py\n"
                "import threading\n"
                "class CacheStore:\n"
                "    def __init__(self):\n"
                "        self._data = {}\n"
                "        self._lock = threading.Lock()\n"
                "    def get(self, key):\n"
                "        return self._data.get(key)\n"
                "    def delete(self, key):\n"
                "        if key in self._data:\n"
                "            del self._data[key]\n\n"
                "# FILE: tests/test_store.py\n"
                "def test_concurrent_delete():\n"
                "    store = CacheStore()\n"
                "    store._data['k'] = 1\n"
                "    store.delete('k')\n"
                "    assert store.get('k') is None\n"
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
                role="Explorer",
                system_prompt=(
                    "You are the OpenCode Explorer agent. Inspect the shared repository snapshot "
                    "and pinpoint the exact files, symbols, and root cause of the issue."
                ),
                user_prompt_template=(
                    "## Repository Snapshot\n{repo_context}\n\n"
                    f"## Issue\n{issue}\n\n"
                    "Identify the root cause, affected symbols, and minimal editing plan."
                ),
                publish_artifacts=("repo_context",),
                output_artifact_name="exploration_notes",
                output_artifact_kind="note",
                estimated_cost=2.0,
                max_tokens=1024,
            ),
            AgentStepSpec(
                step_id="builder",
                role="Builder",
                system_prompt=(
                    "You are the OpenCode Builder agent. Produce a clean unified diff patch "
                    "fixing the issue while preserving all public APIs and invariants."
                ),
                user_prompt_template=(
                    "## Repository Snapshot\n{repo_context}\n\n"
                    "## Explorer Notes\n{out_explorer}\n\n"
                    f"## Issue\n{issue}\n\n"
                    "Output a clean unified diff fixing the bug."
                ),
                depends_on=("explorer",),
                reuse_artifacts=("repo_context", "exploration_notes"),
                output_artifact_name="patch_diff",
                output_artifact_kind="diff",
                estimated_cost=3.0,
                max_tokens=1536,
            ),
            AgentStepSpec(
                step_id="verifier",
                role="Verifier",
                system_prompt=(
                    "You are the OpenCode Verifier agent. Audit the proposed patch against the "
                    "repository snapshot for regressions, thread-safety bugs, and edge cases."
                ),
                user_prompt_template=(
                    "## Repository Snapshot\n{repo_context}\n\n"
                    "## Proposed Patch\n{out_builder}\n\n"
                    f"## Issue\n{issue}\n\n"
                    "List concrete test cases and report PASS or actionable defects."
                ),
                depends_on=("builder",),
                reuse_artifacts=("repo_context", "patch_diff"),
                output_artifact_name="verification_log",
                output_artifact_kind="logs",
                estimated_cost=2.0,
                max_tokens=1024,
            ),
            AgentStepSpec(
                step_id="integrator",
                role="Integrator",
                system_prompt=(
                    "You are the OpenCode Integrator agent. Reconcile the patch and verifier report "
                    "into the final release-ready diff and concise commit summary."
                ),
                user_prompt_template=(
                    "## Repository Snapshot\n{repo_context}\n\n"
                    "## Proposed Patch\n{out_builder}\n\n"
                    "## Verification Log\n{out_verifier}\n\n"
                    "Produce the final verified patch and summary."
                ),
                depends_on=("verifier",),
                reuse_artifacts=("repo_context", "patch_diff", "verification_log"),
                estimated_cost=1.5,
                max_tokens=1024,
            ),
        ]
        return steps, artifacts

    def create_cli_proxy(self, *, run_id: str) -> HackIDPrefetchProxy:
        """Create a transparent OpenAI HackID prefetch proxy for unmodified OpenCode CLI."""
        return HackIDPrefetchProxy(
            upstream_url=self.backend.endpoint,
            run_id=run_id,
            framework_kind="open",
            model_name=self.backend.model,
            backend=self.backend,
        )
