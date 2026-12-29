"""Pi Coding Agent Multi-Agent Harness (SWE-Pro V2).

Supports both:
  1. Declarative 3-agent coding DAG (RepoInspector -> PatchAuthor -> TestRunner) with
     content-addressed HackID HashMap + SSD lookahead prefetching;
  2. Transparent OpenAI ``/v1/chat/completions`` loopback proxy (``create_openai_proxy()``)
     for unmodified ``@mariozechner/pi-coding-agent`` CLI sessions (namespace ``hk_piag_*``).
"""
from __future__ import annotations

from typing import Any

from deepinfer.redknot.TransparentModule.base import AgentStepSpec, ArtifactSpec, BaseAgentAdapter
from deepinfer.redknot.TransparentModule.prefetch_proxy import HackIDPrefetchProxy


class PiAgentHarness(BaseAgentAdapter):
    framework_name = "pi_agent"
    dataset_name = "SWE-Pro V2"
    description = "Pi Agent 3-agent coding harness (RepoInspector -> PatchAuthor -> TestRunner) + OpenAI CLI proxy"

    @classmethod
    def sample_task(cls) -> dict[str, Any]:
        return {
            "task_id": "pi-agent-sample-001",
            "issue": "Fix off-by-one pagination cursor when total items is an exact multiple of page_size.",
            "repo_context": (
                "# FILE: api/pagination.py\n"
                "def paginate(items, page, page_size):\n"
                "    start = page * page_size\n"
                "    end = start + page_size\n"
                "    has_next = end <= len(items)\n"
                "    return {'items': items[start:end], 'has_next': has_next}\n\n"
                "# FILE: tests/test_pagination.py\n"
                "def test_exact_multiple():\n"
                "    res = paginate([1, 2, 3, 4], page=1, page_size=2)\n"
                "    assert res['items'] == [3, 4]\n"
                "    assert res['has_next'] is False\n"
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
                step_id="inspector",
                role="RepoInspector",
                system_prompt=(
                    "You are Pi Agent's RepoInspector. Examine the repository snapshot and draft a "
                    "concise, deterministic repair plan."
                ),
                user_prompt_template=(
                    "## Repository Context\n{repo_context}\n\n"
                    f"## Task\n{issue}\n\n"
                    "Identify the failing logic and exact lines to change."
                ),
                publish_artifacts=("repo_context",),
                output_artifact_name="inspection_plan",
                output_artifact_kind="spec",
                estimated_cost=2.0,
                max_tokens=1024,
            ),
            AgentStepSpec(
                step_id="author",
                role="PatchAuthor",
                system_prompt=(
                    "You are Pi Agent's PatchAuthor. Apply the inspection plan and produce a clean, "
                    "minimal unified diff patch."
                ),
                user_prompt_template=(
                    "## Repository Context\n{repo_context}\n\n"
                    "## Inspection Plan\n{out_inspector}\n\n"
                    f"## Task\n{issue}\n\n"
                    "Output the exact unified diff."
                ),
                depends_on=("inspector",),
                reuse_artifacts=("repo_context", "inspection_plan"),
                output_artifact_name="patch_diff",
                output_artifact_kind="diff",
                estimated_cost=3.0,
                max_tokens=1536,
            ),
            AgentStepSpec(
                step_id="tester",
                role="TestRunner",
                system_prompt=(
                    "You are Pi Agent's TestRunner. Trace all edge cases against the patched code "
                    "and return the final verification verdict."
                ),
                user_prompt_template=(
                    "## Repository Context\n{repo_context}\n\n"
                    "## Patch Diff\n{out_author}\n\n"
                    f"## Task\n{issue}\n\n"
                    "Verify the patch against all edge cases and output final PASS/FAIL + final patch."
                ),
                depends_on=("author",),
                reuse_artifacts=("repo_context", "patch_diff"),
                estimated_cost=2.0,
                max_tokens=1024,
            ),
        ]
        return steps, artifacts

    def create_openai_proxy(self, *, run_id: str) -> HackIDPrefetchProxy:
        """Create a transparent OpenAI /v1/chat/completions HackID prefetch proxy for Pi Agent CLI."""
        return HackIDPrefetchProxy(
            upstream_url=self.backend.endpoint,
            run_id=run_id,
            framework_kind="piag",
            model_name=self.backend.model,
            backend=self.backend,
        )

    @staticmethod
    def build_cli_env(proxy_port: int, *, model: str = "deepseek-v4.1-flash") -> dict[str, str]:
        """Environment variables to route stock ``pi`` CLI through ``HackIDPrefetchProxy``."""
        return {
            "OPENAI_BASE_URL": f"http://127.0.0.1:{int(proxy_port)}/v1",
            "OPENAI_API_KEY": "sk-redknot-local",
            "PI_MODEL": model,
        }
