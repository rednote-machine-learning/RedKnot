"""Society of Mind Multi-Hop QA Harness (MuSiQue).

Workflow DAG (3 specialized reasoning agents sharing reference passages):
  decomposer (publishes: reference_passages -> hop_trace)
      |
      v
  skeptic    (reuses: reference_passages, hop_trace -> publishes: audit_critique)
      |
      v
  arbiter    (reuses: reference_passages, hop_trace, audit_critique -> final exact answer)
"""
from __future__ import annotations

from typing import Any

from deepinfer.redknot.TransparentModule.base import AgentStepSpec, ArtifactSpec, BaseAgentAdapter


class SocietyOfMindHarness(BaseAgentAdapter):
    framework_name = "society_of_mind"
    dataset_name = "MuSiQue"
    description = "Society of Mind 3-agent multi-hop QA harness (HopDecomposer -> SkepticAuditor -> ChiefArbiter)"

    @classmethod
    def sample_task(cls) -> dict[str, Any]:
        return {
            "task_id": "musique-sample-001",
            "question": "In what year was the university founded where the architect of Project RedKnot earned a PhD?",
            "reference_passages": (
                "[Passage 1] Project RedKnot's lead systems architect, Dr. Lin Wei, completed doctoral "
                "studies in distributed systems at Harborview Technical University.\n\n"
                "[Passage 2] Harborview Technical University was chartered in 1928 as a coastal engineering "
                "institute before expanding into computer science in 1964.\n\n"
                "[Passage 3] Neighboring Bayshore College was founded in 1912 and specializes in marine biology."
            ),
        }

    def build_workflow(self, task: dict[str, Any]) -> tuple[list[AgentStepSpec], dict[str, ArtifactSpec]]:
        question = str(task.get("question") or "")
        passages = str(task.get("reference_passages") or task.get("context") or "")

        artifacts = {
            "reference_passages": ArtifactSpec(
                name="reference_passages",
                kind="docs",
                content=passages,
                metadata={"task_id": task.get("task_id", "")},
            ),
        }

        steps = [
            AgentStepSpec(
                step_id="decomposer",
                role="HopDecomposer",
                system_prompt=(
                    "You are the HopDecomposer in a Society of Mind multi-hop reasoning ensemble. "
                    "Break the multi-hop question into atomic bridge hops and cite the exact passage "
                    "supporting each hop."
                ),
                user_prompt_template=(
                    "## Reference Passages\n{reference_passages}\n\n"
                    f"## Multi-Hop Question\n{question}\n\n"
                    "Trace each reasoning hop step-by-step and state a provisional answer."
                ),
                publish_artifacts=("reference_passages",),
                output_artifact_name="hop_trace",
                output_artifact_kind="note",
                estimated_cost=2.0,
                max_tokens=768,
            ),
            AgentStepSpec(
                step_id="skeptic",
                role="SkepticAuditor",
                system_prompt=(
                    "You are the SkepticAuditor in a Society of Mind ensemble. Challenge every bridge "
                    "entity and passage citation in the HopDecomposer's trace to catch entity confusion "
                    "or distractor passages."
                ),
                user_prompt_template=(
                    "## Reference Passages\n{reference_passages}\n\n"
                    "## HopDecomposer Trace\n{out_decomposer}\n\n"
                    f"## Multi-Hop Question\n{question}\n\n"
                    "Audit every hop against the raw passages and report any flaw or confirm validity."
                ),
                depends_on=("decomposer",),
                reuse_artifacts=("reference_passages", "hop_trace"),
                output_artifact_name="audit_critique",
                output_artifact_kind="crit",
                estimated_cost=2.0,
                max_tokens=768,
            ),
            AgentStepSpec(
                step_id="arbiter",
                role="ChiefArbiter",
                system_prompt=(
                    "You are the ChiefArbiter in a Society of Mind ensemble. Weigh the decomposer trace "
                    "and skeptic audit against the source passages and emit the concise, exact final answer."
                ),
                user_prompt_template=(
                    "## Reference Passages\n{reference_passages}\n\n"
                    "## HopDecomposer Trace\n{out_decomposer}\n\n"
                    "## SkepticAuditor Critique\n{out_skeptic}\n\n"
                    f"## Multi-Hop Question\n{question}\n\n"
                    "Output the final exact answer."
                ),
                depends_on=("skeptic",),
                reuse_artifacts=("reference_passages", "hop_trace", "audit_critique"),
                estimated_cost=1.5,
                max_tokens=256,
            ),
        ]
        return steps, artifacts
