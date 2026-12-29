"""ChatEval Multi-Referee Debate Harness (FairEval / AgentVerse).

Workflow DAG (4 evaluation personas debating candidate responses over a shared prompt/case):
  referee_a  (publishes: eval_case -> critique_a)
      |
      v
  referee_b  (reuses: eval_case, critique_a -> publishes: critique_b)
      |
      v
  referee_c  (reuses: eval_case, critique_a, critique_b -> publishes: critique_c)
      |
      v
  meta_judge (reuses: eval_case, critique_a, critique_b, critique_c -> final FairEval scores)
"""
from __future__ import annotations

from typing import Any

from deepinfer.redknot.TransparentModule.base import AgentStepSpec, ArtifactSpec, BaseAgentAdapter


class ChatEvalHarness(BaseAgentAdapter):
    framework_name = "chateval"
    dataset_name = "FairEval"
    description = "ChatEval 4-agent multi-referee debate harness (3 Specialist Referees -> MetaJudge)"

    @classmethod
    def sample_task(cls) -> dict[str, Any]:
        return {
            "task_id": "faireval-sample-001",
            "question": "Explain why HTTP/1.1 keep-alive connections can still suffer head-of-line blocking.",
            "response_a": (
                "In HTTP/1.1, requests on a single persistent TCP connection must receive responses "
                "in strict FIFO order. Even with pipelining, a slow response blocks all subsequent "
                "responses queued behind it on the same connection."
            ),
            "response_b": (
                "HTTP/1.1 keep-alive keeps sockets open to save handshakes, which makes everything faster "
                "without any blocking unless the server runs out of memory."
            ),
        }

    def build_workflow(self, task: dict[str, Any]) -> tuple[list[AgentStepSpec], dict[str, ArtifactSpec]]:
        if "eval_case" in task and task["eval_case"]:
            eval_case = str(task["eval_case"])
        else:
            eval_case = (
                f"### User Question\n{task.get('question', '')}\n\n"
                f"### Assistant A Response\n{task.get('response_a', '')}\n\n"
                f"### Assistant B Response\n{task.get('response_b', '')}"
            )

        artifacts = {
            "eval_case": ArtifactSpec(
                name="eval_case",
                kind="docs",
                content=eval_case,
                metadata={"task_id": task.get("task_id", "")},
            ),
        }

        steps = [
            AgentStepSpec(
                step_id="referee_a",
                role="Referee_Accuracy",
                system_prompt=(
                    "You are Referee A (General Public / Technical Accuracy Critic) in ChatEval. "
                    "Evaluate Assistant A vs. Assistant B primarily on technical correctness and precision."
                ),
                user_prompt_template=(
                    "## Evaluation Case\n{eval_case}\n\n"
                    "Provide your accuracy critique and provisional 1-10 scores for A and B."
                ),
                publish_artifacts=("eval_case",),
                output_artifact_name="critique_a",
                output_artifact_kind="crit",
                estimated_cost=2.0,
                max_tokens=512,
            ),
            AgentStepSpec(
                step_id="referee_b",
                role="Referee_Helpfulness",
                system_prompt=(
                    "You are Referee B (Clarity & Helpfulness Critic) in ChatEval. Review the case "
                    "and Referee A's critique, focusing on depth, completeness, and actionability."
                ),
                user_prompt_template=(
                    "## Evaluation Case\n{eval_case}\n\n"
                    "## Referee A Critique\n{out_referee_a}\n\n"
                    "Respond to Referee A and provide your helpfulness evaluation and 1-10 scores."
                ),
                depends_on=("referee_a",),
                reuse_artifacts=("eval_case", "critique_a"),
                output_artifact_name="critique_b",
                output_artifact_kind="crit",
                estimated_cost=2.0,
                max_tokens=512,
            ),
            AgentStepSpec(
                step_id="referee_c",
                role="Referee_Factuality",
                system_prompt=(
                    "You are Referee C (Factuality & Hallucination Auditor) in ChatEval. Check both "
                    "responses and prior referees' arguments for factual errors or position bias."
                ),
                user_prompt_template=(
                    "## Evaluation Case\n{eval_case}\n\n"
                    "## Referee A Critique\n{out_referee_a}\n\n"
                    "## Referee B Critique\n{out_referee_b}\n\n"
                    "Audit factual claims and give your independent 1-10 scores for A and B."
                ),
                depends_on=("referee_b",),
                reuse_artifacts=("eval_case", "critique_a", "critique_b"),
                output_artifact_name="critique_c",
                output_artifact_kind="crit",
                estimated_cost=2.0,
                max_tokens=512,
            ),
            AgentStepSpec(
                step_id="meta_judge",
                role="MetaJudge",
                system_prompt=(
                    "You are the ChatEval MetaJudge. Synthesize all three referees' critiques against "
                    "the original evaluation case and emit the final calibrated verdict and JSON scores."
                ),
                user_prompt_template=(
                    "## Evaluation Case\n{eval_case}\n\n"
                    "## Referee A\n{out_referee_a}\n\n"
                    "## Referee B\n{out_referee_b}\n\n"
                    "## Referee C\n{out_referee_c}\n\n"
                    'Output final JSON: {"score_a": <int>, "score_b": <int>, "winner": "A"|"B"|"Tie", "rationale": "..."}'
                ),
                depends_on=("referee_c",),
                reuse_artifacts=("eval_case", "critique_a", "critique_b", "critique_c"),
                estimated_cost=1.5,
                max_tokens=512,
            ),
        ]
        return steps, artifacts
