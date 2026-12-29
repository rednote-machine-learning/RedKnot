"""AutoGen 4-Agent Long-Document Verification Harness (LongBench 16K-55K).

Workflow DAG (4 specialized agents verifying answers over a shared 16K-55K document corpus):
  reader       (publishes: doc_corpus -> extracted_quotes)
      |
      v
  crosschecker (reuses: doc_corpus, extracted_quotes -> publishes: cross_check_matrix)
      |
      v
  verifier     (reuses: doc_corpus, cross_check_matrix -> publishes: verified_facts)
      |
      v
  synthesizer  (reuses: doc_corpus, verified_facts -> final grounded answer)
"""
from __future__ import annotations

from typing import Any

from deepinfer.redknot.TransparentModule.base import AgentStepSpec, ArtifactSpec, BaseAgentAdapter


class AutoGenHarness(BaseAgentAdapter):
    framework_name = "autogen"
    dataset_name = "LongBench (16K-55K)"
    description = "AutoGen 4-agent long-context harness (EvidenceReader -> CrossChecker -> FactVerifier -> FinalSynthesizer)"

    @classmethod
    def sample_task(cls) -> dict[str, Any]:
        return {
            "task_id": "longbench-sample-001",
            "question": "Which quarterly milestone increased storage throughput by 2.4x, and which team led the migration?",
            "doc_corpus": (
                "Document A (Q1 Operations Review): The Data Plane group evaluated three NVMe namespaces "
                "for checkpoint staging, achieving a 1.3x throughput uplift during Q1 pilot runs.\n\n"
                "Document B (Q2 Storage Architecture Memo): Following the Q2 Asynchronous Prefetch Milestone "
                "(M2.4), led by the Inference Systems team, sharded safetensors loading with pinned host "
                "staging increased storage throughput by 2.4x while cutting tail latency by 58%.\n\n"
                "Document C (Q3 Reliability Audit): All M2.4 production nodes maintained zero silent "
                "corruption events after atomic rename persistence was enforced."
            ),
        }

    def build_workflow(self, task: dict[str, Any]) -> tuple[list[AgentStepSpec], dict[str, ArtifactSpec]]:
        question = str(task.get("question") or task.get("input") or "")
        doc_corpus = str(task.get("doc_corpus") or task.get("context") or "")

        artifacts = {
            "doc_corpus": ArtifactSpec(
                name="doc_corpus",
                kind="docs",
                content=doc_corpus,
                metadata={"task_id": task.get("task_id", "")},
            ),
        }

        steps = [
            AgentStepSpec(
                step_id="reader",
                role="EvidenceReader",
                system_prompt=(
                    "You are AutoGen's EvidenceReader agent. Read the shared long document corpus "
                    "and extract exact verbatim passages relevant to the question."
                ),
                user_prompt_template=(
                    "## Document Corpus\n{doc_corpus}\n\n"
                    f"## Question\n{question}\n\n"
                    "Quote all directly relevant evidence spans verbatim."
                ),
                publish_artifacts=("doc_corpus",),
                output_artifact_name="extracted_quotes",
                output_artifact_kind="note",
                estimated_cost=2.5,
                max_tokens=768,
            ),
            AgentStepSpec(
                step_id="crosschecker",
                role="CrossChecker",
                system_prompt=(
                    "You are AutoGen's CrossChecker agent. Compare the extracted quotes against the "
                    "entire document corpus to detect contradictions, missing caveats, or temporal mismatches."
                ),
                user_prompt_template=(
                    "## Document Corpus\n{doc_corpus}\n\n"
                    "## Extracted Quotes\n{out_reader}\n\n"
                    f"## Question\n{question}\n\n"
                    "Build a cross-check matrix confirming or challenging each quote."
                ),
                depends_on=("reader",),
                reuse_artifacts=("doc_corpus", "extracted_quotes"),
                output_artifact_name="cross_check_matrix",
                output_artifact_kind="crit",
                estimated_cost=2.0,
                max_tokens=768,
            ),
            AgentStepSpec(
                step_id="verifier",
                role="FactVerifier",
                system_prompt=(
                    "You are AutoGen's FactVerifier agent. Verify every factual claim and entity "
                    "against the raw document corpus and output only 100% grounded facts."
                ),
                user_prompt_template=(
                    "## Document Corpus\n{doc_corpus}\n\n"
                    "## Cross-Check Matrix\n{out_crosschecker}\n\n"
                    f"## Question\n{question}\n\n"
                    "List the strictly verified facts required to answer the question."
                ),
                depends_on=("crosschecker",),
                reuse_artifacts=("doc_corpus", "cross_check_matrix"),
                output_artifact_name="verified_facts",
                output_artifact_kind="note",
                estimated_cost=2.0,
                max_tokens=512,
            ),
            AgentStepSpec(
                step_id="synthesizer",
                role="FinalSynthesizer",
                system_prompt=(
                    "You are AutoGen's FinalSynthesizer agent. Produce a concise, precise, and "
                    "strictly grounded final answer based on the verified facts and corpus."
                ),
                user_prompt_template=(
                    "## Document Corpus\n{doc_corpus}\n\n"
                    "## Verified Facts\n{out_verifier}\n\n"
                    f"## Question\n{question}\n\n"
                    "Provide the final answer concisely."
                ),
                depends_on=("verifier",),
                reuse_artifacts=("doc_corpus", "verified_facts"),
                estimated_cost=1.5,
                max_tokens=512,
            ),
        ]
        return steps, artifacts
