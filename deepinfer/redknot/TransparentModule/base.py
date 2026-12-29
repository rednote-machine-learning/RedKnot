"""Declarative Multi-Agent Workflow DAG, Static Reuse Planner, and BaseAgentAdapter.

Core idea (Technical Report Section 2.1):
  Because a multi-agent workflow executes as a known DAG of specialized roles,
  the harness knows *before* running the workflow:
    1. **Where to capture (Hack KV Cache)**: which step first ingests or produces each
       shared artifact (``publish_artifacts``) -> compute HackID, register in HashMap,
       persist/associate KV cache on SSD/HBM.
    2. **Where to reuse (Reuse KV Cache)**: which downstream steps read an already-published
       artifact behind a distinct role prompt (``reuse_artifacts``) -> pass ``X-RedKnot-Hack-Ids``
       and consume hot HBM KV states without redundant prefill.
    3. **What to preload ahead of time (SSD Lookahead Prefetch)**: for step ``t``, dispatch
           F_t = unique(R_t || L_t)
       where ``R_t`` are step ``t``'s reused HackIDs and ``L_t`` are downstream successor
       steps' upcoming HackIDs (``prefetch_next_artifacts``), overlapping SSD -> HBM loading
       with step ``t``'s model inference.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
import time
from typing import Any, Callable

from .hack_kv_backend import RedKnotHackKVBackend, unique_preserve_order

_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


@dataclass
class ArtifactSpec:
    """A shared context artifact passed across subagents in a multi-agent DAG."""

    name: str
    kind: str = "file"  # e.g., "file", "repo", "docs", "diff", "crit", "spec"
    content: str = ""
    token_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentStepSpec:
    """Declarative specification of one agent node inside a multi-agent DAG."""

    step_id: str
    role: str
    system_prompt: str
    user_prompt_builder: Callable[[dict[str, str], dict[str, ArtifactSpec]], str] | None = None
    user_prompt_template: str = ""
    depends_on: tuple[str, ...] = ()
    # Explicit or auto-inferred artifact names (mapped to HackIDs at runtime)
    publish_artifacts: tuple[str, ...] = ()
    reuse_artifacts: tuple[str, ...] = ()
    prefetch_next_artifacts: tuple[str, ...] = ()
    # Optional output artifact produced by this step's LLM response (captured for downstream reuse)
    output_artifact_name: str = ""
    output_artifact_kind: str = "crit"
    # Estimated compute weight for static DAG critical-path computation
    estimated_cost: float = 1.0
    critical_path: bool = False
    max_tokens: int = 1024
    temperature: float = 0.0


@dataclass
class CompiledStepPlan:
    """Statically analyzed Hack-KV execution plan for one workflow step."""

    step_id: str
    role: str
    order_index: int
    critical_path: bool
    depends_on: tuple[str, ...]
    publish_artifacts: tuple[str, ...]
    reuse_artifacts: tuple[str, ...]
    prefetch_next_artifacts: tuple[str, ...]
    lookahead_union: tuple[str, ...]  # unique(R_t || L_t)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "role": self.role,
            "order_index": self.order_index,
            "critical_path": self.critical_path,
            "depends_on": list(self.depends_on),
            "publish_artifacts": list(self.publish_artifacts),
            "reuse_artifacts": list(self.reuse_artifacts),
            "prefetch_next_artifacts": list(self.prefetch_next_artifacts),
            "lookahead_union": list(self.lookahead_union),
        }


class WorkflowDAG:
    """Static DAG analyzer that computes topological order, critical path, and SSD lookahead sets."""

    def __init__(self, framework: str, steps: list[AgentStepSpec]) -> None:
        self.framework = str(framework)
        self.steps = list(steps)
        self._by_id = {s.step_id: s for s in self.steps}
        if len(self._by_id) != len(self.steps):
            raise ValueError(f"Duplicate step_id in workflow DAG for {framework}")

    def topological_order(self) -> list[AgentStepSpec]:
        indeg = {s.step_id: 0 for s in self.steps}
        children: dict[str, list[str]] = {s.step_id: [] for s in self.steps}
        for s in self.steps:
            for dep in s.depends_on:
                if dep not in self._by_id:
                    raise ValueError(f"Step {s.step_id!r} depends on unknown step {dep!r}")
                indeg[s.step_id] += 1
                children[dep].append(s.step_id)

        ready = [s.step_id for s in self.steps if indeg[s.step_id] == 0]
        order: list[AgentStepSpec] = []
        while ready:
            sid = ready.pop(0)
            order.append(self._by_id[sid])
            for ch in children[sid]:
                indeg[ch] -= 1
                if indeg[ch] == 0:
                    ready.append(ch)
        if len(order) != len(self.steps):
            raise ValueError(f"Cycle detected in workflow DAG for {self.framework}")
        return order

    def compile_plan(self) -> list[CompiledStepPlan]:
        """Infer critical path, exact KV capture/reuse points, and lookahead prefetch sets."""
        ordered = self.topological_order()
        children: dict[str, list[AgentStepSpec]] = {s.step_id: [] for s in ordered}
        for s in ordered:
            for dep in s.depends_on:
                children[dep].append(s)

        # Compute longest-path cost to mark DAG critical path nodes automatically.
        dist: dict[str, float] = {}
        parent: dict[str, str | None] = {}
        for s in ordered:
            if not s.depends_on:
                dist[s.step_id] = float(s.estimated_cost)
                parent[s.step_id] = None
            else:
                best_dep = max(s.depends_on, key=lambda d: dist[d])
                dist[s.step_id] = dist[best_dep] + float(s.estimated_cost)
                parent[s.step_id] = best_dep
        crit_set: set[str] = set()
        if ordered:
            cur: str | None = max(dist, key=lambda sid: dist[sid])
            while cur is not None:
                crit_set.add(cur)
                cur = parent[cur]

        published_so_far: set[str] = set()
        plans: list[CompiledStepPlan] = []
        for idx, s in enumerate(ordered):
            # Capture/publish points: declared publish_artifacts + output artifact name.
            pub = list(s.publish_artifacts)
            if s.output_artifact_name and s.output_artifact_name not in pub:
                pub.append(s.output_artifact_name)
            # Reuse points: declared reuse_artifacts that were already published upstream
            # (or explicitly declared by the adapter).
            reuse = unique_preserve_order(list(s.reuse_artifacts))
            # Lookahead prefetch L_t: explicitly declared + auto-inferred from direct DAG children
            # (or immediate next topological step when sequential).
            inferred_next: list[str] = list(s.prefetch_next_artifacts)
            for ch in children[s.step_id]:
                inferred_next.extend(ch.reuse_artifacts)
            if not children[s.step_id] and idx + 1 < len(ordered):
                inferred_next.extend(ordered[idx + 1].reuse_artifacts)
            lookahead = unique_preserve_order(inferred_next)
            # Eq. (2): F_t = unique(R_t || L_t)
            f_t = unique_preserve_order(reuse + lookahead)
            is_crit = bool(s.critical_path or (s.step_id in crit_set))
            plans.append(
                CompiledStepPlan(
                    step_id=s.step_id,
                    role=s.role,
                    order_index=idx,
                    critical_path=is_crit,
                    depends_on=s.depends_on,
                    publish_artifacts=tuple(unique_preserve_order(pub)),
                    reuse_artifacts=tuple(reuse),
                    prefetch_next_artifacts=tuple(lookahead),
                    lookahead_union=tuple(f_t),
                )
            )
            published_so_far.update(pub)
        return plans


class BaseAgentAdapter:
    """Base multi-agent harness orchestrating Hack-KV capture, HashMap lookup, SSD prefetch, and reuse."""

    framework_name: str = "base"
    dataset_name: str = "generic"
    description: str = "Base RedKnot-MLA multi-agent workflow adapter"

    def __init__(
        self,
        backend: RedKnotHackKVBackend | None = None,
        *,
        endpoint: str = "http://127.0.0.1:18410/v1",
        model: str = "deepseek-v4.1-flash",
        ssd_cache_dir: str = "/tmp/redknot_ssd_kv_cache",
    ) -> None:
        self._owns_backend = backend is None
        self.backend = (
            backend
            if backend is not None
            else RedKnotHackKVBackend(
                endpoint=endpoint,
                model=model,
                ssd_cache_dir=ssd_cache_dir,
            )
        )

    def build_workflow(self, task: dict[str, Any]) -> tuple[list[AgentStepSpec], dict[str, ArtifactSpec]]:
        """Subclasses return ``(steps, initial_artifacts)`` describing the agent DAG."""
        raise NotImplementedError

    @classmethod
    def sample_task(cls) -> dict[str, Any]:
        """Return a realistic default task payload for CLI planning and smoke testing."""
        return {"question": f"Sample task for {cls.framework_name}"}

    def plan_workflow(self, task: dict[str, Any] | None = None) -> dict[str, Any]:
        """Return the statically compiled Hack-KV capture / reuse / SSD-prefetch plan."""
        steps, artifacts = self.build_workflow(task if task is not None else self.sample_task())
        dag = WorkflowDAG(self.framework_name, steps)
        plans = dag.compile_plan()
        return {
            "framework": self.framework_name,
            "dataset": self.dataset_name,
            "num_steps": len(plans),
            "initial_artifacts": [
                {"name": a.name, "kind": a.kind, "char_len": len(a.content), "est_tokens": a.token_count or max(1, len(a.content) // 4)}
                for a in artifacts.values()
            ],
            "steps": [p.to_dict() for p in plans],
        }

    def _build_user_prompt(
        self,
        step: AgentStepSpec,
        outputs: dict[str, str],
        artifacts: dict[str, ArtifactSpec],
    ) -> str:
        if step.user_prompt_builder is not None:
            return step.user_prompt_builder(outputs, artifacts)
        ctx = {**{f"out_{k}": v for k, v in outputs.items()}, **{k: a.content for k, a in artifacts.items()}}
        return _PLACEHOLDER_RE.sub(lambda m: ctx[m.group(1)] if m.group(1) in ctx else m.group(0), step.user_prompt_template)

    def run_workflow(
        self,
        task: dict[str, Any],
        *,
        run_id: str | None = None,
        dry_run: bool = False,
        mock_executor: Callable[[AgentStepSpec, list[dict[str, str]], dict[str, Any]], dict[str, Any]] | None = None,
        kv_snapshot_provider: Callable[[str, ArtifactSpec], dict[str, Any] | None] | None = None,
        release_on_finish: bool = True,
        delete_ssd_on_finish: bool = False,
    ) -> dict[str, Any]:
        """Execute the multi-agent DAG with proactive Hack-KV registration, SSD prefetch, and reuse."""
        t0 = time.perf_counter()
        eff_run_id = str(run_id or f"{self.framework_name}-{int(time.time() * 1000)}")
        steps, artifacts = self.build_workflow(task)
        dag = WorkflowDAG(self.framework_name, steps)
        compiled_plans = dag.compile_plan()
        step_by_id = {s.step_id: s for s in steps}

        # Map artifact_name -> hack_id within this workflow run
        name_to_hack_id: dict[str, str] = {}
        # Pre-register initial shared artifacts whose content is already known before Step 0
        for name, art in artifacts.items():
            if art.content:
                entry = self.backend.register_artifact(
                    art.content,
                    kind=art.kind,
                    run_id=eff_run_id,
                    artifact_name=name,
                    token_count=art.token_count,
                    metadata={"framework": self.framework_name, **art.metadata},
                )
                name_to_hack_id[name] = entry.hack_id

        step_outputs: dict[str, str] = {}
        step_records: list[dict[str, Any]] = []
        tot_prompt = tot_prefix = tot_nonprefix = tot_deep_skip = 0

        try:
            for plan in compiled_plans:
                step = step_by_id[plan.step_id]

                # 1. Resolve R_t (reuse_artifacts) and L_t (prefetch_next_artifacts) -> HackIDs
                r_ids = [name_to_hack_id[n] for n in plan.reuse_artifacts if n in name_to_hack_id]
                l_ids = [name_to_hack_id[n] for n in plan.prefetch_next_artifacts if n in name_to_hack_id]
                f_ids = unique_preserve_order(r_ids + l_ids)  # Eq. (2): F_t = unique(R_t || L_t)

                # 2. Fire asynchronous SSD -> HBM lookahead prefetch BEFORE issuing the LLM step
                prefetch_receipt = self.backend.prefetch_hack_ids(
                    f_ids,
                    run_id=eff_run_id,
                    critical_path=plan.critical_path,
                    notify_remote=(not dry_run and mock_executor is None),
                )

                # 2b. Consume (await) any local SSD-backed reuse KV tensors into HBM (Algorithm 1)
                ticket_by_id = {
                    t["hack_id"]: t["status"]
                    for t in (prefetch_receipt.get("local_tickets") or [])
                }
                hbm_consumed_ids: list[str] = []
                for rid in r_ids:
                    if ticket_by_id.get(rid) in ("hbm_hit", "prefetching"):
                        loaded = self.backend.resolve_hack_kv(rid)
                        if loaded is not None:
                            hbm_consumed_ids.append(rid)

                # 3. Resolve publish_artifacts that are already materialized (input shared files/docs)
                pub_input_ids: list[str] = []
                for pname in plan.publish_artifacts:
                    if pname in artifacts and artifacts[pname].content:
                        if pname not in name_to_hack_id:
                            entry = self.backend.register_artifact(
                                artifacts[pname].content,
                                kind=artifacts[pname].kind,
                                run_id=eff_run_id,
                                artifact_name=pname,
                                token_count=artifacts[pname].token_count,
                                producer_step=step.step_id,
                                producer_role=step.role,
                            )
                            name_to_hack_id[pname] = entry.hack_id
                        pub_input_ids.append(name_to_hack_id[pname])

                # 4. Build role-distinct messages and invoke backend (or mock/dry-run)
                user_text = self._build_user_prompt(step, step_outputs, artifacts)
                messages = [
                    {"role": "system", "content": step.system_prompt},
                    {"role": "user", "content": user_text},
                ]
                call_meta = {
                    "run_id": eff_run_id,
                    "step_id": step.step_id,
                    "role": step.role,
                    "critical_path": plan.critical_path,
                    "reuse_hack_ids": r_ids,
                    "publish_hack_ids": pub_input_ids,
                    "prefetch_hack_ids": f_ids,
                }
                if dry_run:
                    resp = {
                        "content": f"[dry_run:{self.framework_name}:{step.step_id}]",
                        "wall_s": 0.0,
                        "prompt_tokens": max(1, (len(step.system_prompt) + len(user_text)) // 4),
                        "completion_tokens": 16,
                        "prefix_tokens": 0,
                        "nonprefix_matched_tokens": 0,
                        "deep_skipped_tokens": 0,
                        "verified_reuse_ratio": 0.0,
                    }
                elif mock_executor is not None:
                    resp = mock_executor(step, messages, call_meta)
                else:
                    resp = self.backend.chat_completion(
                        messages,
                        run_id=eff_run_id,
                        session_id=f"{eff_run_id}/{step.step_id}",
                        role=step.role,
                        reuse_hack_ids=r_ids,
                        publish_hack_ids=pub_input_ids,
                        prefetch_hack_ids=f_ids,
                        critical_path=plan.critical_path,
                        max_tokens=step.max_tokens,
                        temperature=step.temperature,
                    )

                content = str(resp.get("content", ""))
                step_outputs[step.step_id] = content

                # 5. Persist any newly published artifacts' KV tensors to SSD tier (if provider given)
                ssd_stored_records: list[dict[str, Any]] = []
                if step.output_artifact_name and content:
                    out_art = ArtifactSpec(
                        name=step.output_artifact_name,
                        kind=step.output_artifact_kind,
                        content=content,
                    )
                    artifacts[step.output_artifact_name] = out_art
                    out_entry = self.backend.register_artifact(
                        content,
                        kind=out_art.kind,
                        run_id=eff_run_id,
                        artifact_name=out_art.name,
                        producer_step=step.step_id,
                        producer_role=step.role,
                    )
                    name_to_hack_id[out_art.name] = out_entry.hack_id
                    if out_entry.hack_id not in pub_input_ids:
                        pub_input_ids.append(out_entry.hack_id)

                if kv_snapshot_provider is not None:
                    for pname in plan.publish_artifacts:
                        art = artifacts.get(pname)
                        hid = name_to_hack_id.get(pname)
                        if art is not None and hid is not None:
                            tensors = kv_snapshot_provider(hid, art)
                            if tensors:
                                ssd_stored_records.append(
                                    self.backend.store_hack_kv(
                                        hid,
                                        tensors,
                                        run_id=eff_run_id,
                                        kind=art.kind,
                                        token_count=art.token_count,
                                    )
                                )

                tot_prompt += int(resp.get("prompt_tokens", 0))
                tot_prefix += int(resp.get("prefix_tokens", 0))
                tot_nonprefix += int(resp.get("nonprefix_matched_tokens", 0))
                tot_deep_skip += int(resp.get("deep_skipped_tokens", 0))

                step_records.append(
                    {
                        "step_id": step.step_id,
                        "role": step.role,
                        "critical_path": plan.critical_path,
                        "publish_hack_ids": pub_input_ids,
                        "reuse_hack_ids": r_ids,
                        "prefetch_hack_ids": f_ids,
                        "hbm_consumed_hack_ids": hbm_consumed_ids,
                        "prefetch_receipt": prefetch_receipt,
                        "ssd_stored": ssd_stored_records,
                        "wall_s": resp.get("wall_s", 0.0),
                        "prompt_tokens": int(resp.get("prompt_tokens", 0)),
                        "completion_tokens": int(resp.get("completion_tokens", 0)),
                        "prefix_tokens": int(resp.get("prefix_tokens", 0)),
                        "nonprefix_matched_tokens": int(resp.get("nonprefix_matched_tokens", 0)),
                        "deep_skipped_tokens": int(resp.get("deep_skipped_tokens", 0)),
                        "verified_reuse_ratio": float(resp.get("verified_reuse_ratio", 0.0)),
                        "output_preview": content[:200],
                    }
                )
        finally:
            release_receipt = None
            if release_on_finish:
                release_receipt = self.backend.release_task(
                    eff_run_id,
                    reason=f"{self.framework_name}_workflow_end",
                    delete_ssd=delete_ssd_on_finish,
                )

        return {
            "framework": self.framework_name,
            "dataset": self.dataset_name,
            "run_id": eff_run_id,
            "dry_run": dry_run,
            "wall_s": round(time.perf_counter() - t0, 4),
            "num_steps": len(step_records),
            "total_prompt_tokens": tot_prompt,
            "total_prefix_tokens": tot_prefix,
            "total_nonprefix_matched_tokens": tot_nonprefix,
            "total_deep_skipped_tokens": tot_deep_skip,
            "verified_total_reuse_ratio": round((tot_prefix + tot_deep_skip) / max(1, tot_prompt), 4),
            "artifact_hack_ids": dict(name_to_hack_id),
            "steps": step_records,
            "outputs": step_outputs,
            "final_output": step_outputs.get(compiled_plans[-1].step_id, "") if compiled_plans else "",
            "release_receipt": release_receipt,
        }
