r"""GPT-Researcher Multi-Agent Deep Research Harness (DeepResearchBench).

Workflow DAG (5-agent Fan-Out / Fan-In research pipeline sharing scraped web corpus):
             planner (publishes: web_corpus -> research_outline)
            /       \
           v         v
    tech_analyst   comp_analyst  (both reuse: web_corpus, research_outline)
            \       /
             v     v
           synthesizer (reuses: web_corpus, technical_findings, comparative_findings -> draft_report)
                |
                v
             editor    (reuses: web_corpus, draft_report -> final cited report)

Demonstrates true branching DAG critical-path computation and multi-branch lookahead
SSD prefetching F_t = unique(R_t || L_t).
"""
from __future__ import annotations

from typing import Any

from deepinfer.redknot.TransparentModule.base import AgentStepSpec, ArtifactSpec, BaseAgentAdapter


class GPTResearcherHarness(BaseAgentAdapter):
    framework_name = "gpt_researcher"
    dataset_name = "DeepResearchBench"
    description = "GPT-Researcher 5-agent branching research DAG (Planner -> Dual Analysts -> Synthesizer -> Editor)"

    @classmethod
    def sample_task(cls) -> dict[str, Any]:
        return {
            "task_id": "deepresearch-sample-001",
            "query": "Compare KV cache reuse mechanisms for multi-agent LLM serving: Prefix Caching vs. Head-Decoupled Cross-Prefix Reuse.",
            "web_corpus": (
                "[Source 1] Standard prefix caching requires strict token-by-token prefix identity from "
                "position 0. When a multi-agent workflow prepends a distinct role system prompt before a "
                "shared document, prefix reuse drops to 0%.\n\n"
                "[Source 2] Hybrid MLA/SWA architectures exhibit decoupled head sensitivity: sliding-window "
                "local heads depend on local boundaries, while sparse global MLA heads preserve retrieval "
                "fidelity across shifted positions when boundary KV tokens are selectively recomputed.\n\n"
                "[Source 3] Tiered SSD-to-HBM lookahead prefetching exploits static workflow DAG knowledge "
                "to preload downstream agents' shared artifact KV tensors before the next turn begins."
            ),
        }

    def build_workflow(self, task: dict[str, Any]) -> tuple[list[AgentStepSpec], dict[str, ArtifactSpec]]:
        query = str(task.get("query") or task.get("topic") or task.get("question") or "")
        web_corpus = str(task.get("web_corpus") or task.get("context") or task.get("documents") or "")

        artifacts = {
            "web_corpus": ArtifactSpec(
                name="web_corpus",
                kind="docs",
                content=web_corpus,
                metadata={"task_id": task.get("task_id", "")},
            ),
        }

        steps = [
            AgentStepSpec(
                step_id="planner",
                role="ResearchPlanner",
                system_prompt=(
                    "You are the GPT-Researcher Planner. Inspect the collected evidence corpus "
                    "and formulate a structured research outline with sub-questions for specialist analysts."
                ),
                user_prompt_template=(
                    "## Collected Web Evidence Corpus\n{web_corpus}\n\n"
                    f"## Research Query\n{query}\n\n"
                    "Produce a concise research outline splitting technical mechanisms and comparative trade-offs."
                ),
                publish_artifacts=("web_corpus",),
                output_artifact_name="research_outline",
                output_artifact_kind="spec",
                estimated_cost=2.0,
                max_tokens=768,
            ),
            AgentStepSpec(
                step_id="tech_analyst",
                role="TechnicalAnalyst",
                system_prompt=(
                    "You are the Technical Analyst. Extract architectural mechanics, algorithms, and "
                    "system invariants strictly grounded in the evidence corpus."
                ),
                user_prompt_template=(
                    "## Collected Web Evidence Corpus\n{web_corpus}\n\n"
                    "## Research Outline\n{out_planner}\n\n"
                    f"## Research Query\n{query}\n\n"
                    "Write the detailed technical mechanism analysis with inline source citations."
                ),
                depends_on=("planner",),
                reuse_artifacts=("web_corpus", "research_outline"),
                output_artifact_name="technical_findings",
                output_artifact_kind="note",
                estimated_cost=3.0,
                max_tokens=1024,
            ),
            AgentStepSpec(
                step_id="comp_analyst",
                role="ComparativeAnalyst",
                system_prompt=(
                    "You are the Comparative Analyst. Contrast performance, memory footprint, and "
                    "failure modes across approaches using the evidence corpus."
                ),
                user_prompt_template=(
                    "## Collected Web Evidence Corpus\n{web_corpus}\n\n"
                    "## Research Outline\n{out_planner}\n\n"
                    f"## Research Query\n{query}\n\n"
                    "Write a structured comparative analysis highlighting trade-offs and limitations."
                ),
                depends_on=("planner",),
                reuse_artifacts=("web_corpus", "research_outline"),
                output_artifact_name="comparative_findings",
                output_artifact_kind="note",
                estimated_cost=2.5,
                max_tokens=1024,
            ),
            AgentStepSpec(
                step_id="synthesizer",
                role="EvidenceSynthesizer",
                system_prompt=(
                    "You are the Evidence Synthesizer. Merge the technical and comparative analyst "
                    "reports into a cohesive draft research report verified against the source corpus."
                ),
                user_prompt_template=(
                    "## Collected Web Evidence Corpus\n{web_corpus}\n\n"
                    "## Technical Findings\n{out_tech_analyst}\n\n"
                    "## Comparative Findings\n{out_comp_analyst}\n\n"
                    f"## Research Query\n{query}\n\n"
                    "Draft a complete, well-structured Markdown research report."
                ),
                depends_on=("tech_analyst", "comp_analyst"),
                reuse_artifacts=("web_corpus", "technical_findings", "comparative_findings"),
                output_artifact_name="draft_report",
                output_artifact_kind="docs",
                estimated_cost=2.5,
                max_tokens=1536,
            ),
            AgentStepSpec(
                step_id="editor",
                role="ReportEditor",
                system_prompt=(
                    "You are the Final Report Editor. Fact-check citations against the original web "
                    "corpus, remove redundancy, and emit the publication-ready final report."
                ),
                user_prompt_template=(
                    "## Collected Web Evidence Corpus\n{web_corpus}\n\n"
                    "## Draft Report\n{out_synthesizer}\n\n"
                    "Audit every claim against the corpus and output the final polished report."
                ),
                depends_on=("synthesizer",),
                reuse_artifacts=("web_corpus", "draft_report"),
                estimated_cost=1.5,
                max_tokens=1536,
            ),
        ]
        return steps, artifacts
