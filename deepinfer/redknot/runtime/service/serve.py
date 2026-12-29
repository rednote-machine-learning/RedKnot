"""OpenAI HTTP/OOB endpoint for the pure native CP8 continuous engine owner."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from urllib.parse import unquote,urlsplit
import uuid
import subprocess

from .api_field_binder import bind_request_fields
from .checkpoint_codec import CheckpointCodec,token_encoding
from .engine_bridge import TokenRequest
from .native_owner import NativeOwner
from .oob_codec import WorkflowOOBCodec
from .registry import EventRegistry


def terminal_sse(response):
    base={k:response[k] for k in ('id','model','created')};base['object']='chat.completion.chunk'
    chunks=[]
    for choice in response['choices']:
        message=choice['message'];index=choice['index']
        delta=dict(message)
        if delta.get('tool_calls'):
            delta['tool_calls']=[dict(call,index=i) for i,call in enumerate(delta['tool_calls'])]
        chunks.append(dict(base,choices=[dict(index=index,delta=delta,finish_reason=None)]))
        chunks.append(dict(base,choices=[dict(index=index,delta={},finish_reason=choice['finish_reason'])]))
    chunks.append(dict(base,choices=[],usage=response['usage']))
    return (''.join('data: '+json.dumps(x,ensure_ascii=False)+'\n\n' for x in chunks)+'data: [DONE]\n\n').encode()


class Server(ThreadingHTTPServer):
    daemon_threads=True
    request_queue_size=128
    def __init__(self,config,config_path):
        self.config=config;self.directory=Path(config['output_dir'])
        self.directory.mkdir(parents=True,exist_ok=False);self.writer=threading.Lock();self._req_log_fp=(self.directory/'requests.jsonl').open('a',encoding='utf8')
        self.monitor_stop=threading.Event()
        self.monitor=threading.Thread(target=self._monitor_GPU,daemon=True,name='GPU-resource-observer')
        self.monitor.start()
        self.owner=NativeOwner(config,self.record,on_task_release=self._release_task_metadata)
        startup=self.owner.initialize(config_path)
        from deepinfer.redknot.runtime.service.native_fields import NativeFields
        self.agent_fields=NativeFields()
        self.registry=EventRegistry(config['model_identity'],self.owner.llm.get_tokenizer(),
            self.directory/'workflow',model_id=config['model_id'])
        self.base_codec=CheckpointCodec(config['encoder_path'],self.owner.llm.get_tokenizer(),
            thinking_mode=config.get('thinking_mode','thinking'),reasoning_effort=config.get('reasoning_effort',75))
        self.codec=WorkflowOOBCodec(self.base_codec,config['scope_sha256'],self.registry.lookup,encode=token_encoding)
        self.hack_registry=None;self.hack_ssd_cache=None
        self._init_hack_kv_store(config)
        super().__init__((config.get('host','127.0.0.1'),config['port']),Handler)
        self.startup=startup

    def _init_hack_kv_store(self,config):
        self.kv_reaper=None
        try:
            repo_root=str(Path(__file__).resolve().parents[4])
            if repo_root not in sys.path:
                sys.path.insert(0,repo_root)
            from deepinfer.redknot.TransparentModule.hack_id_registry import HackIDRegistry
            from deepinfer.redknot.TransparentModule.ssd_kv_cache import SSDHBMKVCacheManager
            from deepinfer.redknot.KVCacheManager.gc_reaper import KVLifecycleReaper, LifecyclePolicy
            ssd_dir=Path(config.get('ssd_hack_kv_dir') or (self.directory/'ssd_hack_kv'))
            self.hack_registry=HackIDRegistry(ssd_dir,default_model_id=config.get('model_name',config.get('model_id','deepseek-v4.1-flash')),persist=True)
            self.hack_ssd_cache=SSDHBMKVCacheManager(
                ssd_dir,
                registry=self.hack_registry,
                hbm_budget_bytes=int(config.get('ssd_hack_kv_budget_bytes',2<<30)),
                target_device=str(config.get('ssd_hack_kv_device','cpu')),
                max_workers=int(config.get('ssd_hack_kv_workers',4)),
            )
            self.kv_reaper=KVLifecycleReaper(
                hbm_pool=None,
                ssd_cache=self.hack_ssd_cache,
                policy=LifecyclePolicy(
                    ssd_idle_ttl_s=float(config.get('ssd_idle_ttl_s',1800.0)),
                    ssd_quota_bytes=int(config.get('ssd_quota_bytes',200<<30)),
                    sweep_interval_s=float(config.get('ssd_gc_interval_s',30.0)),
                ),
            )
            self.kv_reaper.start()
        except Exception as err:
            self.record(event='hack_kv_init_skipped',error_type=type(err).__name__,error=str(err))

    def _release_task_metadata(self,run_id):
        reg=self.registry.release_run(run_id) if hasattr(self,'registry') else None
        fields=self.agent_fields.release_task(run_id) if hasattr(self,'agent_fields') else None
        hack_kv=(self.hack_ssd_cache.evict_run(run_id,delete_ssd=bool(self.config.get('ssd_hack_kv_delete_on_release',False)))
                 if getattr(self,'hack_ssd_cache',None) is not None else None)
        return dict(event_registry=reg,native_fields=fields,hack_kv=hack_kv)

    def _monitor_GPU(self):
        from deepinfer.redknot.runtime.head_pic.native.accel_backend import query_device_telemetry
        while not self.monitor_stop.is_set():
            stamp=time.time_ns()
            try:
                row=dict(epoch_ns=stamp,**query_device_telemetry())
            except Exception as error:row=dict(epoch_ns=stamp,error_type=type(error).__name__,error=str(error))
            with (self.directory/'GPU-resources.jsonl').open('a') as out:out.write(json.dumps(row)+'\n')
            self.monitor_stop.wait(1.)

    def record(self,**fields):
        row=dict(schema='unified-head-native-service-event-v1',epoch_ns=time.time_ns(),**fields)
        line=json.dumps(row,ensure_ascii=False)+'\n'
        with self.writer:
            self._req_log_fp.write(line)
            self._req_log_fp.flush()

    def capabilities(self):
        unified=self.config['strategy']=='native_prefix_plus_unified'
        head_tp=unified or self.config['strategy']=='tp_prefix'
        owner=getattr(self,'owner',None)
        owner_alive=bool(owner is not None and not getattr(owner,'failed',None)
                         and not getattr(owner,'stopping',False)
                         and getattr(owner,'thread',None) is not None and owner.thread.is_alive())
        value=dict(schema='unified-head-native-service-capabilities-v1',ready=owner_alive,
            owner_failed=getattr(owner,'failed',None) if owner is not None else 'no_owner',
            strategy=self.config['strategy'],url=f'http://127.0.0.1:{self.config["port"]}/v1',
            model_identity=self.config['model_identity'],native_prefix_enabled=True,
            actual_max_num_seqs=int(self.config.get('max_num_seqs',4)),GPU_resources=self.config['GPU_resources'],
            enabled_features=dict(head_aware_pic=unified,head_pages=unified,cow=unified,tp_head_balance=head_tp,
                                  auto_cross_agent_span_reuse=bool(self.config.get('auto_reuse_enabled',True) and unified),
                                  task_lifecycle_release=True,
                                  hack_kv_registry=bool(getattr(self,'hack_registry',None) is not None),
                                  ssd_hack_kv_prefetch=bool(getattr(self,'hack_ssd_cache',None) is not None),
                                  worker_hbm_ssd_tier=True,
                                  operator_ssot='deepinfer.model_executor.layers.redknot_attention.kernels',
                                  auto_hbm_budget=self.config.get('head_cache_mode','fixed')=='auto_hbm'),
            native_bank_page_consumer_hook_installed=head_tp,
            head_output_cache_used_as_KV=False,numerical_reference_model_passes=0,
            native_request_receipt_schema='unified-native-logical-request-v1',
            native_request_log=str(self.directory/'requests.jsonl'),
            operator_evidence_required_for_actual_hit=True,
            installed_capability_is_not_actual_cache_hit=True,
            native_SWA_ring_slots_reclaimed=0,
            native_global_compressor_still_executed=True,
            native_global_compressor_compute_scope=('full_layers_and_retained_deep_rows'
                if self.config.get('pic_compute_mode')=='full' else 'all_current_rows'),
            actual_full_compute_savings_require_operator_receipts=True,
            concurrency_scope='actual_initialized_native_slots_not_observed_occupancy',
            original_S1_runtime_installed=False)
        value.update(self.startup)
        return value


class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(self,*args):pass
    def respond(self,status,body,*,content_type='application/json',headers=None):
        if not isinstance(body,bytes):body=json.dumps(body,ensure_ascii=False).encode()
        self.send_response(status);self.send_header('Content-Type',content_type)
        self.send_header('Content-Length',str(len(body)))
        for k,v in (headers or {}).items():self.send_header(k,str(v))
        self.end_headers();self.wfile.write(body)

    def do_GET(self):
        path=urlsplit(self.path).path
        if path=='/v1/models':
            return self.respond(200,dict(object='list',data=[dict(id=self.server.config['model_name'],object='model',owned_by='native')]))
        if path in ('/health','/v1/redknot/workflow/capabilities'):
            caps=self.server.capabilities()
            return self.respond(200 if caps.get('ready') else 503,caps)
        if path=='/v1/redknot/stats':
            return self.respond(200,self.server.owner.stats())
        if path=='/v1/redknot/hack/stats':
            cache=getattr(self.server,'hack_ssd_cache',None)
            if cache is None:
                return self.respond(200,dict(enabled=False))
            return self.respond(200,dict(enabled=True,**cache.stats()))
        if path=='/v1/redknot/kv/status':
            cache=getattr(self.server,'hack_ssd_cache',None)
            reaper=getattr(self.server,'kv_reaper',None)
            owner_stats=self.server.owner.stats() if hasattr(self.server,'owner') else None
            return self.respond(200,dict(
                schema='redknot-4layer-kv-status-v1',
                operator_ssot='deepinfer.model_executor.layers.redknot_attention.kernels',
                layers_connected=dict(
                    layer1_transparent_hack_kv=bool(cache is not None),
                    layer2_redknot_attention=True,
                    layer3_kvcache_management=bool(reaper is not None),
                    layer4_operator_ssot='deepinfer.model_executor.layers.redknot_attention.kernels',
                ),
                owner_stats=owner_stats,
                hack_ssd_cache=cache.stats() if cache is not None else None,
                gc_reaper=reaper.stats() if reaper is not None else None,
            ))
        if path.startswith('/v1/redknot/runs/') and path.endswith('/requests'):
            target_run=unquote(path[len('/v1/redknot/runs/'):-len('/requests')])
            req_log=self.server.directory/'requests.jsonl'
            rows=[]
            if req_log.is_file():
                with req_log.open('r',encoding='utf8') as fp:
                    for line in fp:
                        if 'HTTP_completed' not in line:
                            continue
                        try:
                            ev=json.loads(line)
                        except Exception:
                            continue
                        if ev.get('event')!='HTTP_completed':
                            continue
                        rep=ev.get('report') or {}
                        if target_run and target_run!='*' and str(rep.get('run_id',''))!=target_run:
                            continue
                        auto=rep.get('auto_reuse_summary') or {}
                        N=int(rep.get('N',0));P=int(rep.get('P',0))
                        sk=int(rep.get('operator_verified_deep_skipped_tokens',0))
                        rows.append(dict(
                            request_uid=ev.get('request_uid'),
                            run_id=rep.get('run_id'),
                            prompt_tokens=N,
                            completion_tokens=int(rep.get('output_tokens',0)),
                            prefix_tokens=P,
                            nonprefix_matched_tokens=int(auto.get('auto_matched_tokens',0)),
                            deep_skipped_tokens=sk,
                            verified_reuse_ratio=round((P+sk)/max(1,N),4),
                            ttft_s=round((int(rep.get('first_raw_token_epoch_ns',0))-int(rep.get('received_epoch_ns',0)))/1e9,3),
                            finish_reason=rep.get('finish_reason'),
                            elapsed_s=round(int(ev.get('elapsed_ns',0))/1e9,3),
                        ))
            return self.respond(200,dict(run_id=target_run,requests=rows))
        self.respond(404,dict(error='Unknown route'))

    def _parse_task_path(self,*,require_release_suffix):
        path=urlsplit(self.path).path
        prefix='/v1/redknot/tasks/'
        if not path.startswith(prefix):return None
        rest=path[len(prefix):]
        if require_release_suffix:
            if rest=='release':return ''
            if not rest.endswith('/release'):return None
            return unquote(rest[:-len('/release')])
        if not rest or rest=='release' or rest.endswith('/release'):return None
        return unquote(rest)

    def do_DELETE(self):
        uid=uuid.uuid4().hex
        try:
            run_id=self._parse_task_path(require_release_suffix=False)
            if not run_id:
                return self.respond(404,dict(error='Unknown route'))
            receipt=self.server.owner.release_task(run_id,reason='http_delete_task')
            return self.respond(200,receipt)
        except BaseException as error:
            self.server.record(event='HTTP_failed',request_uid=uid,error_type=type(error).__name__,error=str(error))
            self.respond(500,dict(error=dict(message=str(error),type=type(error).__name__),capture_id=uid))

    def do_POST(self):
        uid=uuid.uuid4().hex;began=time.time_ns()
        try:
            route=urlsplit(self.path).path
            task_release_target=self._parse_task_path(require_release_suffix=True)
            length=int(self.headers.get('Content-Length','0'))
            if task_release_target is not None:
                if not 0<=length<=1<<20:raise ValueError('Bounded JSON body required')
                payload=json.loads(self.rfile.read(length)) if length>0 else {}
                run_id=task_release_target or payload.get('run_id') or payload.get('task') or self.headers.get('x-redknot-run-id') or self.headers.get('x-redknot-task')
                if not isinstance(run_id,str) or not run_id.strip():
                    return self.respond(400,dict(error='Nonempty run_id/task required'))
                reason=str(payload.get('reason') or 'http_post_task_release')
                receipt=self.server.owner.release_task(run_id.strip(),reason=reason)
                return self.respond(200,receipt)
            if not 0<length<=64<<20:raise ValueError('Bounded JSON body required')
            raw=self.rfile.read(length);payload=json.loads(raw)
            if route=='/v1/redknot/workflow/events':
                res=self.server.registry.ingest(payload)
                end_run=res.get('task_end_run_id')
                if end_run:
                    res['task_release']=self.server.owner.release_task(end_run,reason='oob_workflow_end')
                return self.respond(200,res)
            if route=='/v1/redknot/hack/register':
                reg=getattr(self.server,'hack_registry',None)
                if reg is None:
                    return self.respond(503,dict(error='Hack-KV registry disabled'))
                text=str(payload.get('text') or '')
                if not text:
                    return self.respond(400,dict(error='Nonempty text required'))
                entry=reg.register(
                    text,
                    kind=str(payload.get('kind') or 'file'),
                    run_id=str(payload.get('run_id') or self.headers.get('x-redknot-run-id') or 'global'),
                    artifact_name=str(payload.get('artifact_name') or ''),
                    token_count=int(payload.get('token_count') or 0),
                    producer_step=str(payload.get('producer_step') or ''),
                    producer_role=str(payload.get('producer_role') or ''),
                    metadata=payload.get('metadata') if isinstance(payload.get('metadata'),dict) else None,
                )
                return self.respond(200,dict(status='registered',entry=entry.to_dict()))
            if route=='/v1/redknot/hack/prefetch':
                cache=getattr(self.server,'hack_ssd_cache',None)
                if cache is None:
                    return self.respond(503,dict(error='SSD Hack-KV prefetch disabled'))
                hack_ids=[str(h).strip() for h in (payload.get('hack_ids') or []) if str(h).strip()]
                run_id=str(payload.get('run_id') or self.headers.get('x-redknot-run-id') or 'global')
                tickets=cache.prefetch_batch(hack_ids)
                ticket_dicts=[t.to_dict() for t in tickets]
                worker_pf=None
                if hasattr(self.server,'owner') and hasattr(self.server.owner,'prefetch_ssd_run'):
                    worker_pf=self.server.owner.prefetch_ssd_run(run_id,wait=bool(payload.get('sync_workers',False)))
                self.server.record(event='hack_kv_prefetch',request_uid=uid,run_id=run_id,
                    critical_path=bool(payload.get('critical_path',False)),tickets=ticket_dicts,worker_prefetch=worker_pf)
                return self.respond(200,dict(status='accepted',run_id=run_id,tickets=ticket_dicts,worker_prefetch=worker_pf))
            if route=='/v1/redknot/kv/demote':
                run_id=str(payload.get('run_id') or payload.get('task') or self.headers.get('x-redknot-run-id') or '').strip()
                if not run_id:
                    return self.respond(400,dict(error='Nonempty run_id required'))
                reason=str(payload.get('reason') or 'http_post_kv_demote')
                async_write=bool(payload.get('async_write',True))
                res=self.server.owner.demote_run_to_ssd(run_id,reason=reason,async_write=async_write)
                return self.respond(200,res)
            if route=='/v1/redknot/kv/gc':
                ttl_s=payload.get('ttl_s')
                force_expire=bool(payload.get('force_expire',False))
                reaper=getattr(self.server,'kv_reaper',None)
                srv_gc=reaper.sweep_once(now_ns=(time.time_ns()+int(1e15)) if force_expire else None) if reaper is not None else None
                worker_gc=self.server.owner.gc_ssd(ttl_s=ttl_s,force_expire=force_expire) if hasattr(self.server,'owner') else None
                return self.respond(200,dict(status='gc_completed',server_gc=srv_gc,worker_gc=worker_gc))
            if route=='/v1/redknot/hack/evict':
                cache=getattr(self.server,'hack_ssd_cache',None)
                if cache is None:
                    return self.respond(503,dict(error='SSD Hack-KV cache disabled'))
                del_ssd=bool(payload.get('delete_ssd',False))
                if payload.get('run_id'):
                    res=cache.evict_run(str(payload['run_id']),delete_ssd=del_ssd)
                else:
                    hids=[str(h).strip() for h in (payload.get('hack_ids') or []) if str(h).strip()]
                    res=cache.evict_hack_ids(hids,delete_ssd=del_ssd)
                return self.respond(200,dict(status='evicted',**res))
            if route!='/v1/chat/completions':return self.respond(404,dict(error='Unknown route'))
            run=self.headers.get('x-redknot-run-id');client=self.headers.get('x-redknot-plan-request') or self.headers.get('x-redknot-request-uid') or self.headers.get('x-redknot-request-id')
            run=run or self.headers.get('x-redknot-task')
            effective_run=run or 'global'
            session=self.headers.get('x-redknot-session');message=self.headers.get('x-redknot-message')
            declaration=self.server.registry.declaration(run,client) if run and client else None
            if declaration is not None and (declaration.get('session_id')!=session or declaration.get('user_message_id')!=message):
                declaration=None  # OOB failure computes normally, never retries the agent.
            bound=bind_request_fields(payload,declaration,self.server.registry.lookup) if declaration else dict(uses=[],decisions=[dict(reason='native_declaration_unavailable')])
            with self.server.codec.bind_request(bound['uses']):rendered=self.server.codec.render(payload)
            docs=self.server.registry.qualified_documents(rendered,bound['uses'])
            critical_hdr=str(self.headers.get('x-redknot-critical-path','')).strip().lower()
            hack_ids=[h.strip() for h in str(self.headers.get('x-redknot-hack-ids','')).split(',') if h.strip()]
            pub_hack_ids=[h.strip() for h in str(self.headers.get('x-redknot-publish-hack-ids','')).split(',') if h.strip()]
            pre_hack_ids=[h.strip() for h in str(self.headers.get('x-redknot-prefetch-hack-ids','')).split(',') if h.strip()]
            hack_tickets=[]
            if getattr(self.server,'hack_ssd_cache',None) is not None and (hack_ids or pre_hack_ids):
                hack_tickets=[t.to_dict() for t in self.server.hack_ssd_cache.prefetch_batch(hack_ids+pre_hack_ids)]
            context=dict(request_uid=uid,native_request_id=uid,client_request_uid=client,
                run_id=effective_run,session_id=session,agent_role=(declaration or {}).get('agent_role') or self.headers.get('x-redknot-role'),
                critical_path=critical_hdr in ('1','true','yes'),
                hack_ids=hack_ids,publish_hack_ids=pub_hack_ids,prefetch_hack_ids=pre_hack_ids,
                hack_prefetch_tickets=hack_tickets,
                received_epoch_ns=began,documents=docs,binding_decisions=bound['decisions'],
                model_id=self.server.config['model_id'],input_ids_sha256=rendered['input_ids_sha256'])
            original_docs=self.server.agent_fields.qualify_original(context)
            new_docs,handoffs,literals=self.server.agent_fields.prepare(self.server.base_codec,payload,rendered,self.headers,context)
            context['documents'].extend(new_docs)
            context['field_handoff_proofs']=handoffs
            context['field_docs_count']=len(new_docs)
            if self.server.config.get('save_request_json') or __import__('os').environ.get('REDKNOT_SAVE_REQUEST_JSON')=='1':
                (self.server.directory/(uid+'.request.json')).write_bytes(raw)
            self.server.record(event='HTTP_received',context=context,input_ids_sha256=rendered['input_ids_sha256'])
            budget=payload.get('max_completion_tokens',payload.get('max_tokens'))
            if budget is None:budget=self.server.config.get('max_model_len',270336)-len(rendered['input_ids'])
            request=TokenRequest(uid,tuple(rendered['input_ids']),budget,'prefix',time.perf_counter(),
                temperature=payload.get('temperature',0.),top_p=payload.get('top_p',1.),
                seed=payload.get('seed',0),documents=tuple(rendered['prefix_documents']),prefix_scope=effective_run)
            if payload.get('stream'):
                from deepinfer.redknot.runtime.service.native_live_stream import LiveStream
                self.live=LiveStream(self,request,self.server.config['model_name'])
                report=self.live.submit(self.server.owner,request,context)
            else:
                report=self.server.owner.submit(request,context)
            ids=report['output_ids']
            if not ids:raise RuntimeError('Native output is empty')
            # Parse the actual terminal completion once. This is formatting,
            # not a second inference or per-token full-prefix re-decode.
            stream=self.server.base_codec.completion_stream(uid);stream.ids=list(ids[:-1])
            deltas=stream.feed(ids[-1],finished=True,finish_reason=report['finish_reason'])
            assistant=dict(role='assistant',content='',reasoning_content='');finish=report['finish_reason']
            for delta in deltas:
                for field in ('content','reasoning_content'):
                    if field in delta:assistant[field]+=delta[field]
                if 'tool_calls' in delta:
                    assistant.setdefault('tool_calls',[]).extend({k:v for k,v in call.items() if k!='index'} for call in delta['tool_calls'])
                if 'finish_reason' in delta:finish=delta['finish_reason']
            self.server.agent_fields.commit(run,session,client,uid,report,assistant,context['documents'])
            prefix_toks=int(report.get('P',0))
            op_deep_skipped=int(report.get('operator_verified_deep_skipped_tokens',0))
            auto_sum=report.get('auto_reuse_summary') or {}
            auto_matched=int(auto_sum.get('auto_matched_tokens',0))
            ptoks=len(request.prompt_token_ids)
            verified_ratio=round((prefix_toks+op_deep_skipped)/ptoks,4) if ptoks>0 else 0.0
            response=dict(id='chatcmpl-'+uid,object='chat.completion',created=int(time.time()),
                model=self.server.config['model_name'],choices=[dict(index=0,message=assistant,finish_reason=finish)],
                usage=dict(
                    prompt_tokens=ptoks,completion_tokens=len(ids),total_tokens=ptoks+len(ids),
                    prompt_tokens_details=dict(
                        cached_tokens=prefix_toks+op_deep_skipped,
                        redknot_prefix_tokens=prefix_toks,
                        redknot_nonprefix_matched_tokens=auto_matched,
                        redknot_deep_skipped_tokens=op_deep_skipped,
                        redknot_verified_reuse_ratio=verified_ratio,
                    ),
                ))
            self.server.record(event='HTTP_completed',request_uid=uid,report=report,
                elapsed_ns=time.time_ns()-began,logical_model_request=True)
            if payload.get('stream'):
                self.live.finish(response)
                self.server.record(event='native_sse_sent',request_uid=uid,first_semantic_sent_epoch_ns=self.live.first_content_ns,terminal_sent_epoch_ns=time.time_ns())
                return
            self.respond(200,response,
                content_type='text/event-stream' if payload.get('stream') else 'application/json',
                headers={
                    'x-redknot-capture-id':uid,
                    'x-redknot-prefix-tokens':str(prefix_toks),
                    'x-redknot-nonprefix-matched-tokens':str(auto_matched),
                    'x-redknot-deep-skipped-tokens':str(op_deep_skipped),
                    'x-redknot-reuse-ratio':str(verified_ratio),
                    **({'x-redknot-hack-prefetch-tickets':str(len(hack_tickets))} if hack_tickets else {}),
                })
        except (BrokenPipeError,ConnectionResetError):
            self.server.record(event='HTTP_disconnected',request_uid=uid)
            if hasattr(self.server.owner,'abort_request'):
                self.server.owner.abort_request(uid)
        except BaseException as error:
            self.server.record(event='HTTP_failed',request_uid=uid,error_type=type(error).__name__,error=str(error))
            if getattr(self,'live',None) is not None:
                return self.live.error(error)
            self.respond(500,dict(error=dict(message=str(error),type=type(error).__name__),capture_id=uid))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True);args=parser.parse_args()
    cfg=json.loads(args.config.read_text());server=Server(cfg,args.config)
    ready=server.capabilities();ready.update(pid=__import__('os').getpid(),
        start_ticks=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),
        service_plan_sha256=__import__('os').environ.get('REDKNOT_SERVICE_PLAN_SHA256'))
    (server.directory/'ready.json').write_text(json.dumps(ready,indent=2)+'\n')
    try:server.serve_forever(poll_interval=.2)
    finally:
        server.server_close()
        try:server._req_log_fp.close()
        except Exception:pass
        if getattr(server,'kv_reaper',None) is not None:
            try:server.kv_reaper.stop()
            except Exception:pass
        if getattr(server,'hack_ssd_cache',None) is not None:
            try:server.hack_ssd_cache.close()
            except Exception:pass
        try:server.owner.close()
        finally:server.monitor_stop.set();server.monitor.join(timeout=4)


if __name__=='__main__':main()
