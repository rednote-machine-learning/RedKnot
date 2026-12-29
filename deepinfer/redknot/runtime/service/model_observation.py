"""Observe existing native graph capture and compacted prompt forwards."""
import json
import os
from pathlib import Path


def observe_graph_capture(config):
    from deepinfer.worker.base import WorkerBase
    original=WorkerBase.warm_up_model
    def warm_up(worker,*args,**kwargs):
        value=original(worker,*args,**kwargs)
        runner=worker.model_runner
        main=runner.cuda_graph_runner
        draft=runner.dflash_cuda_graph_runner
        from deepinfer.redknot.runtime.service import worker_bootstrap
        handler=worker_bootstrap._runtime
        allocator=getattr(handler,"allocator",None)
        pages=allocator.snapshot()["pages"] if allocator is not None else []
        if pages:
            raise RuntimeError("Non-prefix material cache already populated before service admission")
        record=dict(cold_resident_material_pages=0,material_store_initialized=allocator is not None,cp_rank=worker.cp_rank, nextn=runner.nextn, main_graph=runner.use_cuda_graph,
                    draft_graph=runner.dflash_use_cuda_graph, main_captured=sorted((main.graphs or {}).keys()) if main else [],
                    draft_captured=sorted((draft.graphs or {}).keys()) if draft else [],pid=os.getpid())
        if not (record["nextn"]==5 and record["main_graph"] and record["draft_graph"] and
                record["main_captured"] and record["draft_captured"]):
            raise RuntimeError("The requested native D-Spark and main/draft graphs were not captured")
        path=Path(config["receipt_dir"])/f"capture-cp{worker.cp_rank}.json"
        temporary=path.with_suffix(".writing");temporary.write_text(json.dumps(record));temporary.replace(path)
        return value
    WorkerBase.warm_up_model=warm_up


def mark_interval(ctx, uid, layer, kind, start, end):
    if not hasattr(ctx, "source_spans"):
        ctx.source_spans = {}
    spans=ctx.source_spans.setdefault((uid, layer, kind), [])
    if spans and spans[-1][1]==start:
        spans[-1][1]=end
    else:
        spans.append([start,end])


def mark_positions(ctx, uid, layer, kind, positions):
    if not positions:
        return
    first=previous=positions[0]
    for pos in positions[1:]:
        if pos!=previous+1:
            mark_interval(ctx,uid,layer,kind,first,previous+1)
            first=pos
        previous=pos
    mark_interval(ctx,uid,layer,kind,first,previous+1)


def joined(spans):
    intervals=[]
    for a,b in sorted(spans):
        if intervals and intervals[-1][1]>=a:
            intervals[-1][1]=max(b,intervals[-1][1])
        else:
            intervals.append([a,b])
    return intervals


def observed_rows(ctx, completed, success):
    # A whole-row claim requires a *finished* active compact decoder call.
    active=ctx.compact_state is not None
    verified=bool(success and (not active or completed))
    by_uid={f["request_uid"]:[] for f in ctx.frames}
    if active and verified:
        req_by_uid={r.request_uid:r for r in ctx.plan.requests}
        sel_rows=ctx.plan.selected_original_rows
        for frame in ctx.frames:
            start, end=frame["native_rows"]
            q_start=frame["q_start"]
            spans=by_uid[frame["request_uid"]]
            req=req_by_uid.get(frame["request_uid"])
            cur=start
            if req is not None:
                for row in sel_rows[req.selected_start:req.selected_end]:
                    if row<start or row>=end:
                        continue
                    if cur<row:
                        spans.append([q_start+cur-start,q_start+row-start])
                    cur=row+1
            if cur<end:
                spans.append([q_start+cur-start,q_start+end-start])
    result=[]
    for frame in ctx.frames:
        uid=frame["request_uid"]
        observed=getattr(ctx,"source_spans",{}) if verified else {}
        def source(kind):
            spans=[span for (u,_,k),items in observed.items() if u==uid and k==kind for span in items]
            return joined(spans)
        swa,global_kv=source('swa'),source('global_unchanged')
        result.append(dict(request_uid=uid,native_request_id=frame["native_request_id"],
                           q_start=frame["q_start"],q_end=frame["q_end"],
                           operator_verified_nonprefix=verified,actual_nonprefix_spans=joined(swa+global_kv),
                           actual_swa_source_spans=swa,actual_unchanged_global_source_spans=global_kv,
                           operator_verified_deep_skip=verified,deep_skipped_target_spans=by_uid[uid]))
    return result
