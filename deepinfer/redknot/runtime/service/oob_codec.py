"""Event-bound material positions without changing the original chat payload.

A context-local declaration is supplied by the authenticated workflow event
registry after native-ID→API-field binding. Internal CPU marker renders locate
only those declared fields. No old text or substring matching selects material.
"""
import copy
import ast
import inspect
import textwrap
import importlib
from pathlib import Path
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import uuid

_BINDINGS=ContextVar('redknot_workflow_OOB_bindings',default=())


def text_sha(text):return hashlib.sha256(text.encode('utf8')).hexdigest()
def token_sha(ids):return hashlib.sha256(json.dumps(list(ids),separators=(',',':')).encode()).hexdigest()


def source_field(payload,use):
    index=use['message_index'];messages=payload['messages']
    if type(index) is not int or not 0<=index<len(messages):raise ValueError('invalid_actual_message_index')
    message=messages[index];bi=use.get('content_block_index')
    if isinstance(message.get('content'),str):
        if bi is not None:raise ValueError('string_content_has_no_block')
        return message,'content'
    blocks=message.get('content')
    if not isinstance(blocks,list) or type(bi) is not int or not 0<=bi<len(blocks):raise ValueError('invalid_explicit_content_block')
    block=blocks[bi]
    if block.get('type')!='text' or not isinstance(block.get('text'),str):raise ValueError('declared_field_is_not_text')
    return block,'text'


def canonical_material(tokenizer,text,*,encode=None):
    """Fix a token variant at publication, without a future consumer prompt.

    Edge code points are excluded so ordinary surrounding-context BPE merges do
    not normally invalidate the core. Exact actual consumer IDs still decide
    applicability; mismatches remain dense rather than receiver-time rebuilds.
    This is an operator span, not a length-based mechanism eligibility rule.
    """
    if encode is None:
        from service.checkpoint_codec import token_encoding
        encode=token_encoding
    ids,offsets=encode(tokenizer,text);ids=tuple(ids);offsets=tuple(offsets)
    if not ids or len(offsets)!=len(ids):return dict(status='unresolved',reason='publication_has_no_token_geometry')
    start=offsets[0][1];end=offsets[-1][0]
    chosen=[i for i,(a,b) in enumerate(offsets) if start<=a<b<=end]
    if not chosen or chosen!=list(range(chosen[0],chosen[-1]+1)):
        return dict(status='unresolved',reason='canonical_interior_is_not_contiguous')
    a,z=chosen[0],chosen[-1]+1;core=ids[a:z]
    return dict(status='canonicalized',body_sha256=text_sha(text),
        character_range=[start,end],character_coordinate_system='Unicode_code_points',
        canonical_core_sha256=text_sha(text[start:end]),input_ids=core,
        token_ids_sha256=token_sha(core),tokens=len(core),
        prepared_before_consumer_tokenization=True,receiver_payload_used=False)


class WorkflowOOBCodec:
    def __init__(self,base,scope_sha256,material_lookup,*,encode=None,terminal_formatter=None):
        self.base,self.scope_sha256,self.material_lookup=base,scope_sha256,material_lookup
        self.tokenizer=base.tokenizer
        self.terminal_formatter=terminal_formatter
        self.formatter_receipt=dict(terminal_original_feed_calls=0,exception_replay_requests=0)
        if encode is None:
            from .checkpoint_codec import token_encoding
            encode=token_encoding
        self.encode=encode
        self.base_render_with_offsets=None
        if hasattr(type(base),'render'):
            module=importlib.import_module(type(base).__module__)
            if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() not in ('ef8dc7d09c29eb58f450d662fdbd3306a165f0ef37fe27bca8537f73c14cef39', 'e6e165581b541b2cfe726fe4fdf405480885376ddc5d6f6496265ca741744533', '80cea75d8678b042f12bc61ac48c7da941944b650f5da55443202896e2fd9624'):
                raise ValueError('Original checkpoint codec changed')
            fn=type(base).render;tree=ast.parse(textwrap.dedent(inspect.getsource(fn)))
            node=tree.body[0];last=node.body[-1]
            if not isinstance(last,ast.Return) or not isinstance(last.value,ast.Call) or not isinstance(last.value.func,ast.Name) or last.value.func.id!='dict':
                raise ValueError('Original checkpoint render return changed')
            last.value.keywords.append(ast.keyword(arg='token_offsets',value=ast.Name(id='offsets',ctx=ast.Load())))
            node.name='render_with_offsets';namespace=dict(fn.__globals__)
            exec(compile(ast.fix_missing_locations(tree),'<workflow-original-render-offsets-only>','exec'),namespace)
            self.base_render_with_offsets=namespace[node.name]
    @contextmanager
    def bind_request(self,uses):
        token=_BINDINGS.set(tuple(copy.deepcopy(uses)))
        try:yield
        finally:_BINDINGS.reset(token)
    def completion_stream(self,request_id):
        original=self.base.completion_stream(request_id)
        return self.terminal_formatter(original,self.formatter_receipt) if self.terminal_formatter else original
    def render(self,payload):
        baseline_sha=None
        if self.base_render_with_offsets is not None:
            baseline=self.base_render_with_offsets(self.base,payload)
            messages,tools=baseline['messages'],baseline['tools'];prompt=baseline['prompt']
            ids,offsets=baseline['input_ids'],baseline['token_offsets'];prefix_documents=baseline['documents']
            baseline_sha=baseline.get('input_ids_sha256')
        else:
            messages,tools=self.base.normalize_messages(payload)
            prompt=self.base._render(messages);ids,offsets=self.encode(self.tokenizer,prompt);prefix_documents=[]
        ids=ids if isinstance(ids,tuple) else tuple(ids)
        bindings=_BINDINGS.get()
        if not ids or ids[0]!=0 or len(ids)!=len(offsets):raise ValueError('Actual checkpoint token geometry differs')
        if not bindings:
            return dict(prompt=prompt,input_ids=ids,input_ids_sha256=baseline_sha or token_sha(ids),documents=[],
                messages=messages,tools=tools,encoder_sha256=self.base.encoder_sha256 if hasattr(self.base,'encoder_sha256') else
                    '13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2',
                original_encoder_unmodified=True,actual_input_ids_unchanged=True,scope_sha256=self.scope_sha256,
                prefix_documents=prefix_documents,
                OOB_material_decisions=[],prepared_variants_only=True,online_material_rebuilds=0)
        offsets=offsets if isinstance(offsets,tuple) else tuple(offsets)
        marked=copy.deepcopy(payload);selected=[];decisions=[];occupied={}
        for raw_use in bindings:
            use=dict(raw_use)
            if 'origin' in use:
                origin=use['origin'];use.update(origin)
                use['body_sha256']=origin.get('exact_content_sha256')
            decision=dict(material_id=use.get('material_id'),status='dense',reason=None);decisions.append(decision)
            try:
                material=self.material_lookup(use['material_id'])
                if material is None:raise ValueError('unregistered_material')
                built=material.get('backend_result') or {}
                canonical=material.get('canonical') or built.get('binding_variant')
                if canonical is None:raise ValueError('material_has_no_prepared_variant')
                obj,key=source_field(payload,use);body=obj[key]
                if (use['body_sha256']!=text_sha(body) or use['body_sha256']!=material['content_sha256']
                        or use['field_chars']!=[0,len(body)]
                        or use.get('version',material['version'])!=material['version']):
                    raise ValueError('actual_declared_field_or_version_differs')
                if canonical.get('status')!='canonicalized':raise ValueError(canonical.get('reason','no_canonical_variant'))
                a,b=canonical['character_range']
                if not 0<=a<b<=len(body) or text_sha(body[a:b])!=canonical['canonical_core_sha256']:
                    raise ValueError('canonical_material_bytes_changed')
                identity=use['message_index'],use.get('content_block_index')
                if identity in occupied:raise ValueError('multiple_publications_for_same_field_need_explicit_disjoint_projection')
                occupied[identity]=True
                nonce=uuid.uuid4().hex;start='RKPLANSTART'+nonce+'Z';end='RKPLANEND'+nonce+'Z'
                if start in prompt or end in prompt:raise ValueError('internal_marker_collision')
                target,target_key=source_field(marked,use)
                target[target_key]=body[:a]+start+body[a:b]+end+body[b:]
                selected.append((use,material,canonical,start,end,decision))
            except (ValueError,KeyError,TypeError,IndexError) as error:decision['reason']=str(error)
        documents=[];mapped=[]
        if selected:
            tagged_messages,_=self.base.normalize_messages(marked);tagged=self.base._render(tagged_messages)
            pieces=[];cursor=0;length=0
            order=[]
            for item in selected:
                start,end=item[3:5]
                if tagged.count(start)!=1 or tagged.count(end)!=1:raise ValueError('encoder_dropped_or_duplicated_declared_marker')
                order.append((tagged.index(start),tagged.index(end),item))
            for a,b,item in sorted(order,key=lambda x:x[0]):
                use,material,canonical,start,end,decision=item
                if cursor>a or b<a+len(start):raise ValueError('encoder_reordered_declared_field')
                prefix=tagged[cursor:a];body=tagged[a+len(start):b]
                if text_sha(body)!=canonical['canonical_core_sha256']:raise ValueError('encoder_transformed_declared_material')
                begin=length+len(prefix);finish=begin+len(body)
                pieces.extend((prefix,body));length=finish;cursor=b+len(end)
                mapped.append((begin,finish,item))
            pieces.append(tagged[cursor:])
            if ''.join(pieces)!=prompt:raise ValueError('OOB_marker_roundtrip_changed_original_prompt')
            for a,b,item in mapped:
                use,material,canonical,_,_,decision=item
                interior=[i for i,(x,y) in enumerate(offsets) if a<=x<y<=b]
                if not interior or interior!=list(range(interior[0],interior[-1]+1)):
                    decision['reason']='actual_interior_token_geometry_unresolved';continue
                lo,hi=interior[0],interior[-1]+1
                if tuple(ids[lo:hi])!=tuple(canonical['input_ids']):
                    decision['reason']='actual_consumer_token_variant_differs';continue
                doc=dict(input_start=lo,input_end=hi,tokens=hi-lo,document_id=canonical['token_ids_sha256'],
                    token_ids_sha256=canonical['token_ids_sha256'],offline_position=0,online_position=lo,
                    origin=dict(source_kind='workflow_material',material_id=use['material_id'],
                        publication_id=material.get('publication_id') or (material.get('backend_result') or {}).get('handle',{}).get('publication_id'),
                        source_event_ref=material['source_event_ref'],
                        message_index=use['message_index'],content_block_index=use.get('content_block_index'),
                        native_tool_call_id=use.get('native_tool_call_id'),native_task_call_id=use.get('native_task_call_id'),
                        body_sha256=material['content_sha256'],canonical_character_range=canonical['character_range'],
                        actual_prompt_character_range=[a,b],source_mapping='native_event_field_identity_then_marker_roundtrip'))
                if use.get('handle') is not None:
                    lease=use['handle'];doc['native_handle']=copy.deepcopy(lease.get('handle',lease))
                documents.append(doc);decision.update(status='bound_candidate',reason='exact_event_bound_actual_tokens',input_start=lo,input_end=hi)
        return dict(prompt=prompt,input_ids=ids,input_ids_sha256=baseline_sha or token_sha(ids),documents=documents,
            messages=messages,tools=tools,encoder_sha256=self.base.encoder_sha256 if hasattr(self.base,'encoder_sha256') else
                '13231c592e958fb39e2af6001dae69d90e7a36b265702b9b390236fb387599e2',
            original_encoder_unmodified=True,actual_input_ids_unchanged=True,scope_sha256=self.scope_sha256,
            prefix_documents=prefix_documents,
            OOB_material_decisions=decisions,prepared_variants_only=True,online_material_rebuilds=0)
