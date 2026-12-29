"""CAMEL Role-Playing Cooperative Multi-Agent Harness (BroadQA).

Workflow DAG (3 cooperative role-playing agents sharing domain context):
  instructor (publishes: shared_context -> subtask_plan)
      |
      v
  solver     (reuses: shared_context, subtask_plan -> publishes: draft_solution)
      |
      v
  verifier   (reuses: shared_context, draft_solution -> verified final answer)
"""
from __future__ import annotations

from typing import Any

from deepinfer.redknot.TransparentModule.base import AgentStepSpec, ArtifactSpec, BaseAgentAdapter


class CamelHarness(BaseAgentAdapter):
    framework_name = "camel"
    dataset_name = "BroadQA"
    description = "CAMEL 3-agent role-playing cooperative harness (DomainInstructor -> AssistantSolver -> QualityVerifier)"

    @classmethod
    def sample_task(cls) -> dict[str, Any]:
        return {
            "task_id": "broadqa-sample-001",
            "question": "What distinguishes Copy-on-Write KV page sharing from naive deep-copying in multi-agent inference?",
            "shared_context": (
                "Background Note: In multi-agent LLM serving, Copy-on-Write (CoW) KV page management "
                "allows concurrent subagents to share immutable physical HBM pages for common context "
                "segments via reference counting. Private divergence at generation time allocates new "
                "physical pages only for modified tail blocks, avoiding O(N) deep copies and bounding "
                "HBM overhead while ensuring deterministic reclamation when all task references drop to zero."
            ),
        }

    def build_workflow(self, task: dict[str, Any]) -> tuple[list[AgentStepSpec], dict[str, ArtifactSpec]]:
        question = str(task.get("question") or "")
        shared_context = str(task.get("shared_context") or task.get("context") or "")

        artifacts = {
            "shared_context": ArtifactSpec(
                name="shared_context",
                kind="docs",
                content=shared_context,
                metadata={"task_id": task.get("task_id", "")},
            ),
        }

        steps = [
            AgentStepSpec(
                step_id="instructor",
                role="DomainInstructor",
                system_prompt=(
                    "You are the CAMEL AI User (Domain Instructor). Give clear, step-by-step "
                    "instructions to the Assistant Solver grounded in the shared context."
                ),
                user_prompt_template=(
                    "## Shared Domain Context\n{shared_context}\n\n"
                    f"## User Question\n{question}\n\n"
                    "Formulate a focused instruction plan for answering this question accurately."
                ),
                publish_artifacts=("shared_context",),
                output_artifact_name="subtask_plan",
                output_artifact_kind="spec",
                estimated_cost=1.5,
                max_tokens=512,
            ),
            AgentStepSpec(
                step_id="solver",
                role="AssistantSolver",
                system_prompt=(
                    "You are the CAMEL AI Assistant (Expert Solver). Follow the Domain Instructor's "
                    "plan and draft a thorough, concise answer grounded strictly in the shared context."
                ),
                user_prompt_template=(
                    "## Shared Domain Context\n{shared_context}\n\n"
                    "## Domain Instructor Plan\n{out_instructor}\n\n"
                    f"## User Question\n{question}\n\n"
                    "Write the complete draft answer."
                ),
                depends_on=("instructor",),
                reuse_artifacts=("shared_context", "subtask_plan"),
                output_artifact_name="draft_solution",
                output_artifact_kind="note",
                estimated_cost=2.5,
                max_tokens=768,
            ),
            AgentStepSpec(
                step_id="verifier",
                role="QualityVerifier",
                system_prompt=(
                    "You are the CAMEL Quality Verifier. Cross-check the Assistant Solver's draft "
                    "against the shared context for exactness and completeness, then emit the final answer."
                ),
                user_prompt_template=(
                    "## Shared Domain Context\n{shared_context}\n\n"
                    "## Draft Solution\n{out_solver}\n\n"
                    f"## User Question\n{question}\n\n"
                    "Verify accuracy and output the final polished answer."
                ),
                depends_on=("solver",),
                reuse_artifacts=("shared_context", "draft_solution"),
                estimated_cost=1.5,
                max_tokens=512,
            ),
        ]
        return steps, artifacts
