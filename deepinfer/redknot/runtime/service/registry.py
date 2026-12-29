"""Native OpenCode event material registry, without GPU ownership or prebuilds."""
import copy
import hashlib
import json
from pathlib import Path
from threading import RLock
import time

from .oob_codec import canonical_material,token_sha
from .checkpoint_codec import token_encoding


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
        separators=(',',':')).encode()).hexdigest()


class EventRegistry:
    def __init__(self,model_identity,tokenizer,directory,*,model_id=None):
        self.model_identity=model_identity;self.tokenizer=tokenizer
        self.model_id=model_id or model_identity.get('model_id',digest(model_identity))
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
        self.materials={};self.declarations={};self.events={};self.lock=RLock()

    def lookup(self,material_id):
        with self.lock:return copy.deepcopy(self.materials.get(material_id))

    def declaration(self,run_id,request_uid):
        with self.lock:return copy.deepcopy(self.declarations.get((run_id,request_uid)))

    def ingest(self,event):
        with self.lock:
            if event.get('schema')!='redknot-native-workflow-event-v1' or event.get('model_identity')!=self.model_identity:
                raise ValueError('Native workflow model/event identity differs')
            key=(event['run_id'],event['event_id']);fingerprint=digest(event)
            if key in self.events:
                if self.events[key]!=fingerprint:raise ValueError('Native event ID was reused with different content')
                return dict(status='recorded',receipt_id=fingerprint,cache_state='native_source_observation_only')
            kind=event['event']
            if kind=='material.publish':
                text=event['content_utf8'];sha=hashlib.sha256(text.encode()).hexdigest()
                if sha!=event['content_sha256'] or event['version']!=sha:raise ValueError('Published material bytes/version differ')
                row=copy.deepcopy(event);row.update(source_event_ref=event['event_id'],
                    publication_id=event['event_id'],consumer_bindings=[],
                    canonical=canonical_material(self.tokenizer,text,encode=token_encoding))
                old=self.materials.get(event['material_id'])
                if old is not None:
                    if any(old[k]!=row[k] for k in ('run_id','version','content_utf8','model_identity')):
                        raise ValueError('An immutable material was overwritten')
                else:self.materials[event['material_id']]=row
            elif kind=='consumer.bind':
                material=self.materials.get(event['material_id'])
                if material is None:raise ValueError('Consumer route arrived without material')
                target=copy.deepcopy(event.get('target') or event.get('consumer') or {})
                material['consumer_bindings'].append(target)
            elif kind=='request.prepare':
                self.declarations[event['run_id'],event['request_uid']]=copy.deepcopy(event)
            # All native dispatch, delivery, plan and end fields remain in the
            # event ledger. Terminal task/run end events additionally signal
            # task-level KV release to the HTTP server/owner.
            with (self.directory/'events.jsonl').open('a',encoding='utf8') as out:
                out.write(json.dumps(dict(received_epoch_ns=time.time_ns(),native_event=event),ensure_ascii=False)+'\n')
            self.events[key]=fingerprint
            result=dict(status='recorded',receipt_id=fingerprint,
                cache_state='native_source_observation_only',standalone_builds=0)
            if kind in ('task.end','run.end','workflow.end'):
                result['task_end_run_id']=event['run_id']
            return result

    def release_run(self,run_id):
        """Remove in-memory materials, declarations and event keys for a finished task."""
        target=str(run_id or '')
        with self.lock:
            mat_keys=[k for k,v in self.materials.items() if v.get('run_id')==target]
            for k in mat_keys:del self.materials[k]
            decl_keys=[k for k in self.declarations if k[0]==target]
            for k in decl_keys:del self.declarations[k]
            evt_keys=[k for k in self.events if k[0]==target]
            for k in evt_keys:del self.events[k]
        return dict(run_id=target,removed_materials=len(mat_keys),
                    removed_declarations=len(decl_keys),removed_events=len(evt_keys))

    def qualified_documents(self,rendered,uses):
        by_material={u['material_id']:u for u in uses};result=[]
        for doc in rendered['documents']:
            origin=doc['origin'];mid=origin['material_id'];material=self.lookup(mid)
            use=by_material[mid];canonical=material['canonical']
            # Event+repository/range identity discovers a source. Token equality
            # verifies only this already bound material's exact request span.
            location=material.get('location');source=material.get('source',{})
            if location is not None:
                identity=dict(kind='repository_material',repository=material.get('repository'),
                    location=location,version=material['version'],representation=material['representation'])
            else:
                identity=dict(kind='explicit_native_delivery',run_id=material['run_id'],
                    material_id=mid,source=source)
            mechanism='mechanism:'+digest(identity)
            lo,hi=doc['input_start'],doc['input_end'];ids=tuple(rendered['input_ids'][lo:hi])
            if token_sha(ids)!=canonical['token_ids_sha256']:raise ValueError('Actual material token variant differs')
            result.append(dict(material_id=mechanism,material_version=material['version'],
                variant_id=canonical['token_ids_sha256'],material_tokens=len(ids),
                material_start=0,material_end=len(ids),input_start=lo,input_end=hi,
                span_token_ids_sha256=canonical['token_ids_sha256'],
                model_id=self.model_id,
                source_event_ref=material['source_event_ref'],
                binding_evidence_ref='native-field:'+digest(use),
                source_material_id=mid,mechanism_material_key=mechanism,
                mechanism_identity=identity,arrival_evidence=use,source=source,
                published_character_range=canonical['character_range']))
        return result
