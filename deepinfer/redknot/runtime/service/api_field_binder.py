"""Resolve OOB native-part declarations in the actual OpenAI API payload.

Tool call IDs select the only field we inspect. Task input uses the header's
current native user-message identity and the API's final user field. Exact
whole-field identity is checked after that structural selection. No text search,
length threshold, alternate rendering, marker or payload mutation is permitted.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib


def sha(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def field(messages, index, block_index=None):
    content=messages[index].get("content")
    if isinstance(content,str):
        if block_index is not None:raise ValueError("string_field_has_no_content_block")
        return content,"/messages/{}/content".format(index),None
    if not isinstance(content,list):raise ValueError("unsupported_actual_content")
    # No content-equality scan to select one block among several. A multi-block
    # renderer needs an explicit native-part→API-block map from the converter.
    if block_index is None:
        if len(content)!=1:raise ValueError("multiple_blocks_need_explicit_converter_mapping")
        block_index=0
    if type(block_index) is not int or not 0<=block_index<len(content):raise ValueError("invalid_explicit_content_block")
    block=content[block_index]
    if not isinstance(block,dict) or block.get("type")!="text" or not isinstance(block.get("text"),str):
        raise ValueError("actual_content_block_is_not_text")
    return block["text"],"/messages/{}/content/{}/text".format(index,block_index),block_index


def native_user_block(messages,index,item):
    """Complete ordered native text-part ↔ actual API-block bijection.

    The exact host ignores text/plain FileParts already expanded into text,
    preserves other nonempty text order, and its provider emits either the
    single string or ordered text blocks. Every block is checked, not searched.
    """
    proof=item.get("native_user_text_projection")
    if (not isinstance(proof,dict) or proof.get("schema")!="pinned-native-user-text-part-projection-v1"
            or proof.get("host_commit")!="545f51d26cc39a907d2867492d498d9607ea5fa4"
            or proof.get("native_converter_sha256")!="bfeb41e03e3788c83d3a031cce0aa1cf19a82c024a09e2a6aadbebb7a3d40d53"
            or proof.get("provider_converter_sha256")!="67ab5407adb1db54db9cabee8068a5c9c239bff70e2c685201802d39534e3795"
            or proof.get("complete") is not True or proof.get("native_message_id")!=item["native_message_id"]):
        raise ValueError("pinned_complete_native_user_projection_required")
    parts=proof.get("text_parts")
    if not isinstance(parts,list) or not parts or any(not isinstance(p,dict) or not p.get("native_part_id") for p in parts):
        raise ValueError("native_user_text_part_inventory_incomplete")
    ids=[p["native_part_id"] for p in parts]
    if len(set(ids))!=len(ids) or item["native_part_id"] not in ids:raise ValueError("native_user_part_identity_ambiguous")
    content=messages[index].get("content")
    if isinstance(content,str):
        if len(parts)!=1:raise ValueError("provider_user_text_part_structure_differs")
        bodies=[content];block=None
    elif isinstance(content,list):
        if len(content)!=len(parts) or any(not isinstance(b,dict) or b.get("type")!="text" or not isinstance(b.get("text"),str) for b in content):
            raise ValueError("provider_user_text_block_inventory_differs")
        bodies=[b["text"] for b in content];block=ids.index(item["native_part_id"])
    else:raise ValueError("unsupported_provider_user_content")
    if any(sha(body)!=part.get("content_sha256") or len(body)!=part.get("characters") for body,part in zip(bodies,parts)):
        raise ValueError("ordered_native_user_to_API_bijection_failed")
    return block


def bind_request_fields(payload, declaration, material_lookup, *, converter_mapping=None):
    """Return native-codec declarations and per-use dense-fallback decisions.

    The caller authenticates the OOB run/model/request identity and immutable
    material registry. ``converter_mapping`` is optional, externally verified
    native_part_id→{message_index,content_block_index}; it is not inferred here.
    Cache READY/residency and actual operator loading are backend decisions.
    """
    original=deepcopy(payload)
    messages=payload.get("messages")
    if not isinstance(messages,list):raise ValueError("Actual API messages required")
    if declaration.get("event")!="request.prepare" or not declaration.get("request_uid"):
        raise ValueError("Exact registered request preparation required")
    if (any(not isinstance(declaration.get(k),str) or not declaration[k] for k in
            ("run_id","session_id","user_message_id")) or not declaration.get("model_identity")):
        raise ValueError("Explicit independent run/model/session/user identity required")
    uses,decisions=[],[]
    for item in declaration.get("uses",[]):
        decision=dict(material_id=item.get("material_id"),native_part_id=item.get("native_part_id"),
                      status="dense_fallback",reason=None)
        decisions.append(decision)
        try:
            material=material_lookup(item["material_id"])
            if material is None:raise ValueError("unregistered_material")
            if material.get("run_id")!=declaration.get("run_id"):raise ValueError("material_run_scope_mismatch")
            if material.get("model_identity")!=declaration.get("model_identity"):raise ValueError("material_model_identity_mismatch")
            mapping=(converter_mapping or {}).get(item.get("native_part_id"))
            if item.get("kind")=="tool_result":
                native_id=item.get("native_call_id")
                candidates=[i for i,m in enumerate(messages) if m.get("role")=="tool" and m.get("tool_call_id")==native_id]
                if not native_id or len(candidates)!=1:raise ValueError("missing_or_ambiguous_actual_tool_call_ID")
                index=candidates[0]
                if item.get("native_message_role")!="assistant":raise ValueError("tool_part_native_owner_is_not_assistant")
            elif item.get("kind") in ("task_prompt","file_attachment","task_notification"):
                if (item.get("native_message_role")!="user"
                        or item.get("native_message_id")!=declaration.get("user_message_id")
                        or (item["kind"]=="task_prompt" and not item.get("native_task_call_id"))):
                    raise ValueError("material_is_not_the_current_native_user_message")
                candidates=[i for i,m in enumerate(messages) if m.get("role")=="user"]
                if not candidates:raise ValueError("actual_task_user_field_absent")
                index=candidates[-1]
                # Consumer binding must be explicit; content equality alone
                # cannot assign one parent's pending task to an arbitrary child.
                targets=material.get("consumer_bindings",[])
                if item["kind"]=="task_prompt":
                    valid=any(t.get("session_id")==declaration.get("session_id")
                              and t.get("native_task_call_id")==item["native_task_call_id"] for t in targets)
                else:
                    valid=any(t.get("session_id")==declaration.get("session_id") and t.get("kind")==item["kind"]
                              and t.get("native_user_message_id")==item["native_message_id"]
                              and t.get("native_part_id")==item["native_part_id"]
                              and (item["kind"]!="task_notification" or t.get("native_task_call_id")==item.get("native_task_call_id")) for t in targets)
                if not valid:raise ValueError("explicit_native_user_material_route_absent")
            else:raise ValueError("unregistered_native_arrival_mechanism")
            if mapping and mapping.get("message_index")!=index:raise ValueError("converter_mapping_disagrees_with_native_identity")
            block_index=mapping.get("content_block_index") if mapping else None
            if item.get("native_user_text_projection") is not None:
                projected_block=native_user_block(messages,index,item)
                if mapping and block_index!=projected_block:raise ValueError("external_mapping_disagrees_with_native_user_projection")
                block_index=projected_block
            elif item.get("kind") in ("file_attachment","task_notification"):
                raise ValueError("native_user_material_projection_missing")
            body,pointer,block_index=field(messages,index,block_index)
            expected=item.get("exact_content_sha256")
            if expected!=material.get("content_sha256") or sha(body)!=expected:
                raise ValueError("actual_API_field_content_differs_from_published_material")
            if item.get("field_chars")!=[0,len(body)]:raise ValueError("actual_whole_field_boundary_differs")
            if sha(material["content_utf8"])!=expected or material["content_utf8"]!=body:
                raise ValueError("material_registry_bytes_changed")
            use=dict(material_id=item["material_id"],request_uid=declaration["request_uid"],
                     session_id=declaration["session_id"],native_message_id=item["native_message_id"],
                     native_part_id=item.get("native_part_id"),native_tool_call_id=item.get("native_call_id"),
                     native_task_call_id=item.get("native_task_call_id"),message_index=index,
                     native_file_part_id=item.get("native_file_part_id"),
                     native_read_declaration_part_id=item.get("native_read_declaration_part_id"),
                     child_session_id=item.get("child_session_id"),
                     content_block_index=block_index,field_chars=[0,len(body)],
                     char_coordinate_system="Unicode_code_points",body_sha256=expected,
                     version=material["version"],representation=material["representation"],
                     api_field_json_pointer=pointer,binding="explicit_native_identity_then_exact_whole_field",
                     cache_readiness_not_assumed=True,actual_KV_loaded_not_assumed=True)
            uses.append(use);decision.update(status="bound_candidate",reason="exact_actual_native_field_verified")
        except (ValueError,KeyError,TypeError,UnicodeError) as error:
            decision["reason"]=str(error)
    if payload!=original:raise AssertionError("OOB binding changed the actual model payload")
    return dict(schema="redknot-actual-API-field-binding-v2",request_uid=declaration["request_uid"],
                uses=uses,decisions=decisions,prompt_and_roles_unchanged=True,
                native_token_coordinates_not_yet_computed=True,actual_KV_load_claimed=False)


def native_codec_uses(binding_result, handles_by_material=None):
    """Adapt only verified API fields to the agreed backend OOB codec schema.

    An absent handle remains absent. This helper never waits/builds at the
    receiver and never promotes registration or READY to an actual cache hit.
    """
    if binding_result.get("schema") not in ("redknot-actual-API-field-binding-v1","redknot-actual-API-field-binding-v2") or not binding_result.get("prompt_and_roles_unchanged"):
        raise ValueError("Verified actual API binding result required")
    result=[]
    for use in binding_result["uses"]:
        value=dict(material_id=use["material_id"],origin=dict(message_index=use["message_index"],
                   content_block_index=use["content_block_index"],field_chars=list(use["field_chars"]),
                   exact_content_sha256=use["body_sha256"]))
        for name in ("native_tool_call_id","native_task_call_id","native_message_id","native_part_id","native_file_part_id","native_read_declaration_part_id","child_session_id","version","representation"):
            if use.get(name) is not None:
                value[name]=use[name]
                value["origin"][name]=use[name]
        handle=(handles_by_material or {}).get(use["material_id"])
        if handle is not None:value["handle"]=handle
        result.append(value)
    return result
