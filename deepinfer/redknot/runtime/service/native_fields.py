"""Bind native agent fields to unchanged DeepSeek checkpoint input and prior finished owner executions."""
from bisect import bisect_left,bisect_right
from copy import deepcopy
from hashlib import sha256
import json
import re
from threading import RLock

def digest(v):
    return sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()

class NativeFields:
    def __init__(self,min_tokens=128):
        self.min=min_tokens
        self.completed={}
        self.first_seen={}
        self.lock=RLock()

    def commit(self,task,session,client,uid,report,assistant,docs=()):
        if not (task and session and client):return
        if (report.get('request_uid'),report.get('native_request_id'))!=(uid,uid) or not report.get('finished_epoch_ns'):
            raise ValueError('Generated handoff source lacks a matching finished native execution')
        key=task,client
        with self.lock:
            for field in docs:self.first_seen.setdefault((task,field['material_id']),(uid,session,report['finished_epoch_ns']))
            if not assistant.get('content') or assistant.get('tool_calls'):return
            if key in self.completed:raise ValueError('Duplicate producer request within workflow task')
            self.completed[key]=(session,uid,tuple(report['output_ids'][:-1]),assistant['content'],report['finished_epoch_ns'])

    def release_task(self,task):
        """Remove completed handoffs and first-seen material records for a finished task."""
        target=str(task or '')
        with self.lock:
            comp_keys=[k for k in self.completed if k[0]==target]
            for k in comp_keys:del self.completed[k]
            seen_keys=[k for k in self.first_seen if k[0]==target]
            for k in seen_keys:del self.first_seen[k]
        return dict(task=target,removed_completed=len(comp_keys),removed_first_seen=len(seen_keys))

    def qualify_original(self,context):
        task=context['run_id'];session=context['session_id'];items=context['documents']
        with self.lock:
            for field in items:
                prior=self.first_seen.get((task,field['material_id']))
                field['prior_prefill_request']=prior[0] if prior else None
                field['prior_prefill_status']='other_session_finished' if prior and prior[1]!=session and prior[2]<=context['received_epoch_ns'] else 'no_prior_remote_consumer'
        return items

    def prepare(self,codec,payload,rendered,headers,context):
        if not (headers.get('x-redknot-task') and headers.get('x-redknot-session')):return [],[],[]
        task=headers['x-redknot-task'];session=headers['x-redknot-session']
        edge=json.loads(headers.get('x-redknot-edges','[]'));docs=json.loads(headers.get('x-redknot-docs','[]'))
        if not isinstance(edge,list) or not isinstance(docs,list):raise ValueError('Invalid workflow sidecar')
        if not edge and not docs:return [],[],[]
        backend=getattr(codec.tokenizer,'backend_tokenizer',codec.tokenizer);text=rendered['prompt']
        encoded=backend.encode(text,add_special_tokens=False);ids=tuple(encoded.ids)
        if ids!=tuple(rendered['input_ids']):raise ValueError('Token IDs disagree with checkpoint renderer')
        starts,ends=zip(*encoded.offsets); source_rows=[]; handoffs=[];literal=[];occupied=[]
        def locate(index):
            msgs=payload['messages']
            if type(index)!=int or not 0<=index<len(msgs) or not isinstance(msgs[index].get('content'),str):return None
            body=msgs[index]['content'];cp=deepcopy(payload);mark='rk_field_'+digest((context['request_uid'],index))
            if mark in text:return None
            cp['messages'][index]['content']=mark
            normalized,_=codec.normalize_messages(cp);s=codec._render(normalized)
            if s.count(mark)!=1:return None
            first,second=s.split(mark)
            if first+body+second!=text:return None
            return len(first),body
        def span(a,b):
            l,r=bisect_left(starts,a),bisect_right(ends,b)
            while l<r and (ends[l]<=starts[l] or starts[l]<a):l+=1
            while l<r and (ends[r-1]<=starts[r-1] or ends[r-1]>b):r-=1
            return l,min(r,len(ids)-1)
        def row(a,b,name,version,src,event,kind):
            if b-a<self.min or any(x<b and a<y for x,y in occupied):return False
            occupied.append((a,b));key='mechanism:'+digest((task,name,version,tuple(ids[a:b])))
            with self.lock:prior=self.first_seen.get((task,key))
            status=('other_session_finished' if prior and prior[1]!=session and prior[2]<=context['received_epoch_ns'] else 'no_prior_remote_consumer')
            sk=digest(ids[a:b]);source_rows.append(dict(material_id=key,mechanism_material_key=key,
                mechanism_identity=dict(kind=kind,task=task,name=name,source=src),material_version=version,variant_id=sk,
                material_tokens=b-a,material_start=0,material_end=b-a,input_start=a,input_end=b,span_token_ids_sha256=sk,
                model_id=context['model_id'],source_event_ref=event,binding_evidence_ref='native-agent-field:'+digest((context['request_uid'],a,b,event)),
                source_material_id=name,source=src,prior_prefill_request=prior[0] if prior else None,prior_prefill_status=status))
            return True
        for e in edge:
            i=e['message_index'];location=locate(i);client=e.get('producer_request_id')
            with self.lock:donor=self.completed.get((task,client))
            if location is None or donor is None:continue
            sender,uid,out,content,when=donor;start,body=location
            if sender==session or sender!=e.get('producer_session') or when>context['received_epoch_ns'] or body.count(content)!=1:continue
            begin=start+body.index(content);end=begin+len(content);l,r=span(begin,end)
            matched=False
            for left,right in [(0,0),(0,1),(1,0),(1,1),(0,2),(2,0),(2,2)]:
                lo,hi=l+left,r-right;seq=ids[lo:hi];count=hi-lo
                if count<self.min:continue
                offsets=[j for j,v in enumerate(out[:len(out)-count+1]) if v==seq[0] and out[j:j+count]==seq]
                if len(offsets)!=1:continue
                source=dict(kind='native_agent_result',workflow=headers.get('x-redknot-workflow'),producer_request_id=uid,producer_session=sender,recipient_session=session)
                if not row(lo,hi,'result:'+uid,sha256(content.encode()).hexdigest(),source,uid,'generated_message'):break
                ref=dict(source_uid=uid,source_start=offsets[0],source_end=offsets[0]+count,target_start=lo,
                         native_task_call_id=client,source_finished_epoch_ns=when,receiver_received_epoch_ns=context['received_epoch_ns'])
                handoffs.append(ref)
                if end==start+len(body):
                    # The checkpoint's literal separator can be reused only until the first real later
                    # message. Capping to a run of declared special IDs excludes free-form content.
                    p=hi
                    while p<min(hi+12,len(ids)-1) and (ends[p]<=end or starts[p]<end):p+=1
                    limit=len(text)
                    for marker in ('__RK_A_FUTURE__','__RK_Z_FUTURE__'):
                        probe=deepcopy(payload)
                        for m in probe['messages'][i+1:]:
                            if isinstance(m.get('content'),str):m['content']=marker
                            elif isinstance(m.get('content'),list):
                                for v in m['content']:
                                    if isinstance(v,dict) and isinstance(v.get('text'),str):v['text']=marker
                        two=codec._render(codec.normalize_messages(probe)[0])
                        same=next((j for j,(u,v) in enumerate(zip(text,two)) if u!=v),min(len(text),len(two)))
                        limit=min(limit,same)
                    z=p
                    while z<min(p+12,len(ids)-1) and end<=starts[z]<ends[z]<=limit:z+=1
                    if p<z:literal.append(dict(ref=ref,lo=starts[lo],hi=ends[hi-1],start=p,end=z))
                matched=True;break
        for d in docs:
            location=locate(d['message_index'])
            if location is None:continue
            start,body=location;a,b=d['start_char'],d['end_char'];name=d['document_id']
            if not (isinstance(name,str) and name and type(a)==type(b)==int and 0<=a<b<=len(body)):raise ValueError('Invalid document binding')
            l,r=span(start+a,start+b);value=body[a:b];raw=backend.encode(value,add_special_tokens=False)
            # Interior is canonical for both sender and recipient even if edge BPEs differ.
            core=tuple(raw.ids[1:-1]);n=len(core)
            if n<self.min:continue
            found=[j for j in range(l,r-n+1) if ids[j:j+n]==core]
            if len(found)==1:row(found[0],found[0]+n,'document:'+name,sha256(value.encode()).hexdigest(),
                dict(kind='framework_document',document_id=name),'doc:'+name,'shared_document')
        return sorted(source_rows,key=lambda d:d['input_start']),handoffs,literal

def make_template(codec,rendered,ctx,literals):
    if not literals:return None
    tok=getattr(codec.tokenizer,'backend_tokenizer',codec.tokenizer);prompt=rendered['prompt'];full=tok.encode(prompt,add_special_tokens=False)
    edits=[];pairs=[]
    for i,b in enumerate(sorted(literals,key=lambda v:v['lo'])):
        marker='{agent_result_'+str(i)+'}'
        if marker in prompt or (edits and b['lo']<edits[-1][1]):return None
        edits.append((b['lo'],b['hi'],marker));pairs.append((b,marker))
    chunks=[];cursor=0
    for l,r,repl in edits:chunks.extend([prompt[cursor:l],repl]);cursor=r
    seq=tok.encode(''.join(chunks)+prompt[cursor:],add_special_tokens=False);slots=[]
    for b,marker in pairs:
        a,z=b['start'],b['end'];left,right=full.offsets[a][0],full.offsets[z-1][1];shift=sum(len(x)-(r-l) for l,r,x in edits if r<=left)
        kept=[i for i,(x,y) in enumerate(seq.offsets) if left+shift<=x<y<=right+shift]
        if not kept or kept!=list(range(kept[0],kept[0]+z-a)) or seq.ids[kept[0]:kept[-1]+1]!=full.ids[a:z]:continue
        slots.append(dict(**b['ref'],slot=marker.strip('{}'),following_start=a,following_count=z-a,template_following=kept[0]))
    return dict(ids=tuple(seq.ids),slots=slots,key=digest((ctx['run_id'],ctx['model_id'],seq.ids,slots))) if slots else None
