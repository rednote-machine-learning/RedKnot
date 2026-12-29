"""ChatDev Multi-Agent Software House Harness (DevBench).

Workflow DAG (4 sequential software-engineering roles sharing spec & codebase):
  architect  (publishes: project_spec -> design_blueprint)
      |
      v
  programmer (reuses: project_spec, design_blueprint -> publishes: source_code)
      |
      v
  reviewer   (reuses: project_spec, design_blueprint, source_code -> publishes: review_report)
      |
      v
  tester     (reuses: project_spec, source_code, review_report -> final tested delivery)
"""
from __future__ import annotations

from typing import Any

from deepinfer.redknot.TransparentModule.base import AgentStepSpec, ArtifactSpec, BaseAgentAdapter


class ChatDevHarness(BaseAgentAdapter):
    framework_name = "chatdev"
    dataset_name = "DevBench"
    description = "ChatDev 4-agent software development harness (Architect -> Programmer -> Reviewer -> Tester)"

    @classmethod
    def sample_task(cls) -> dict[str, Any]:
        return {
            "task_id": "devbench-sample-001",
            "project_spec": (
                "Build a lightweight Python LRU KV-block cache module `lru_blocks.py` supporting:\n"
                "1. Fixed byte capacity `max_bytes` with O(1) `get(key)` and `put(key, payload_bytes)`.\n"
                "2. Exact eviction count and hit-rate metrics via `stats()`.\n"
                "3. Oversized payload bypass when `len(payload_bytes) > max_bytes` without corrupting state.\n"
                "4. Thread-safety via `threading.RLock`."
            ),
        }

    def build_workflow(self, task: dict[str, Any]) -> tuple[list[AgentStepSpec], dict[str, ArtifactSpec]]:
        spec = str(task.get("project_spec") or task.get("requirements") or task.get("question") or "")

        artifacts = {
            "project_spec": ArtifactSpec(
                name="project_spec",
                kind="spec",
                content=spec,
                metadata={"task_id": task.get("task_id", "")},
            ),
        }

        steps = [
            AgentStepSpec(
                step_id="architect",
                role="CEO_CTO_Architect",
                system_prompt=(
                    "You are the ChatDev CEO/CTO Architect. Translate the project specification into "
                    "a concise module design: class signatures, invariants, and edge cases."
                ),
                user_prompt_template=(
                    "## Project Specification\n{project_spec}\n\n"
                    "Produce the architecture blueprint and interface specification."
                ),
                publish_artifacts=("project_spec",),
                output_artifact_name="design_blueprint",
                output_artifact_kind="spec",
                estimated_cost=2.0,
                max_tokens=1024,
            ),
            AgentStepSpec(
                step_id="programmer",
                role="Programmer",
                system_prompt=(
                    "You are the ChatDev Programmer. Implement the complete, self-contained Python "
                    "module satisfying every requirement in the specification and blueprint."
                ),
                user_prompt_template=(
                    "## Project Specification\n{project_spec}\n\n"
                    "## Design Blueprint\n{out_architect}\n\n"
                    "Write clean, production-quality implementation code."
                ),
                depends_on=("architect",),
                reuse_artifacts=("project_spec", "design_blueprint"),
                output_artifact_name="source_code",
                output_artifact_kind="code",
                estimated_cost=3.0,
                max_tokens=2048,
            ),
            AgentStepSpec(
                step_id="reviewer",
                role="CodeReviewer",
                system_prompt=(
                    "You are the ChatDev Code Reviewer. Inspect the source code against the original "
                    "specification and blueprint for bugs, lock leaks, or missing edge cases."
                ),
                user_prompt_template=(
                    "## Project Specification\n{project_spec}\n\n"
                    "## Design Blueprint\n{out_architect}\n\n"
                    "## Implementation Source Code\n{out_programmer}\n\n"
                    "Provide a structured code review listing defects or confirming readiness."
                ),
                depends_on=("programmer",),
                reuse_artifacts=("project_spec", "design_blueprint", "source_code"),
                output_artifact_name="review_report",
                output_artifact_kind="crit",
                estimated_cost=2.0,
                max_tokens=1024,
            ),
            AgentStepSpec(
                step_id="tester",
                role="QATester",
                system_prompt=(
                    "You are the ChatDev QA Software Tester. Incorporate any review fixes, write "
                    "comprehensive unit tests, and produce the final verified deliverable."
                ),
                user_prompt_template=(
                    "## Project Specification\n{project_spec}\n\n"
                    "## Implementation Source Code\n{out_programmer}\n\n"
                    "## Code Review Report\n{out_reviewer}\n\n"
                    "Produce the final hardened module and unit test suite."
                ),
                depends_on=("reviewer",),
                reuse_artifacts=("project_spec", "source_code", "review_report"),
                estimated_cost=2.0,
                max_tokens=1536,
            ),
        ]
        return steps, artifacts
