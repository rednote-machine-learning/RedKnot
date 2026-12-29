"""RepoQA 3-Agent Repository Needle-in-a-Haystack Harness (ReactPy 24K-60K).

Workflow DAG (3 specialized agents sharing a full 24K-60K token repository snapshot):
  scanner  (publishes: repo_snapshot -> candidate_files)
      |
      v
  locator  (reuses: repo_snapshot, candidate_files -> publishes: candidate_function)
      |
      v
  verifier (reuses: repo_snapshot, candidate_function -> exact verified function & path)

Directly reflects the high-reuse multi-agent RepoQA architecture where a 24K-60K
codebase snapshot sits behind distinct agent system prompts across all 3 turns.
"""
from __future__ import annotations

from typing import Any

from deepinfer.redknot.TransparentModule.base import AgentStepSpec, ArtifactSpec, BaseAgentAdapter


class RepoQAHarness(BaseAgentAdapter):
    framework_name = "repoqa"
    dataset_name = "RepoQA (ReactPy 24K-60K)"
    description = "RepoQA 3-agent long-repository search harness (RepoScanner -> NeedleLocator -> PathVerifier)"

    @classmethod
    def sample_task(cls) -> dict[str, Any]:
        return {
            "task_id": "repoqa-reactpy-sample-001",
            "description": "Find the function that converts a camelCase CSS property name into kebab-case.",
            "repo_snapshot": (
                "# === FILE: reactpy/core/vdom.py ===\n"
                "import re\n"
                "_CAMEL_RE = re.compile(r'([A-Z])')\n"
                "def camel_to_kebab(prop: str) -> str:\n"
                "    return _CAMEL_RE.sub(lambda m: '-' + m.group(1).lower(), prop)\n\n"
                "# === FILE: reactpy/core/layout.py ===\n"
                "class Layout:\n"
                "    def __init__(self, root):\n"
                "        self.root = root\n"
                "    def render(self):\n"
                "        return {'tagName': 'div', 'children': []}\n"
            ),
        }

    def build_workflow(self, task: dict[str, Any]) -> tuple[list[AgentStepSpec], dict[str, ArtifactSpec]]:
        desc = str(task.get("description") or task.get("needle_description") or task.get("question") or "")
        repo_snapshot = str(task.get("repo_snapshot") or task.get("context") or "")

        artifacts = {
            "repo_snapshot": ArtifactSpec(
                name="repo_snapshot",
                kind="repo",
                content=repo_snapshot,
                metadata={"task_id": task.get("task_id", "")},
            ),
        }

        steps = [
            AgentStepSpec(
                step_id="scanner",
                role="RepoScanner",
                system_prompt=(
                    "You are the RepoScanner agent. Given a multi-file repository snapshot and a "
                    "natural-language function description, shortlist the top 1-3 candidate files "
                    "and symbols that match the description."
                ),
                user_prompt_template=(
                    "## Repository Snapshot\n{repo_snapshot}\n\n"
                    f"## Target Function Description\n{desc}\n\n"
                    "Return the shortlisted file paths and candidate symbol names."
                ),
                publish_artifacts=("repo_snapshot",),
                output_artifact_name="candidate_files",
                output_artifact_kind="note",
                estimated_cost=2.5,
                max_tokens=512,
            ),
            AgentStepSpec(
                step_id="locator",
                role="NeedleLocator",
                system_prompt=(
                    "You are the NeedleLocator agent. Inspect the exact definitions in the repository "
                    "snapshot for the shortlisted candidates and select the single best matching function."
                ),
                user_prompt_template=(
                    "## Repository Snapshot\n{repo_snapshot}\n\n"
                    "## RepoScanner Shortlist\n{out_scanner}\n\n"
                    f"## Target Function Description\n{desc}\n\n"
                    "Quote the exact function signature, body summary, and file path."
                ),
                depends_on=("scanner",),
                reuse_artifacts=("repo_snapshot", "candidate_files"),
                output_artifact_name="candidate_function",
                output_artifact_kind="code",
                estimated_cost=2.0,
                max_tokens=512,
            ),
            AgentStepSpec(
                step_id="verifier",
                role="PathVerifier",
                system_prompt=(
                    "You are the PathVerifier agent. Cross-check the candidate function directly "
                    "against the repository snapshot to guarantee exact spelling of the function name "
                    "and file path. Output the final answer concisely."
                ),
                user_prompt_template=(
                    "## Repository Snapshot\n{repo_snapshot}\n\n"
                    "## NeedleLocator Candidate\n{out_locator}\n\n"
                    f"## Target Function Description\n{desc}\n\n"
                    "Confirm exact function name and file path in JSON: "
                    '{"function_name": "...", "file_path": "..."}'
                ),
                depends_on=("locator",),
                reuse_artifacts=("repo_snapshot", "candidate_function"),
                estimated_cost=1.5,
                max_tokens=256,
            ),
        ]
        return steps, artifacts
