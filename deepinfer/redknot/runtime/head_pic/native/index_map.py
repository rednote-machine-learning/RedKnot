"""Explicit native-bank -> assembled-page row mapping; no offset guessing."""
def normalize_native_indices(indices, *, native_capacity_rows, assembled_rows,
                             native_to_assembled, phase, evidence_ref):
    import torch
    if (phase not in ('prefill','decode') or type(native_capacity_rows) is not int
            or native_capacity_rows < 0 or type(assembled_rows) is not int or assembled_rows < 0
            or not evidence_ref or not isinstance(native_to_assembled,dict)
            or any(type(k) is not int or not 0<=k<native_capacity_rows or type(v) is not int
                   or not 0<=v<assembled_rows for k,v in native_to_assembled.items())
            or len(set(native_to_assembled.values()))!=len(native_to_assembled)):
        raise ValueError('Authoritative one-to-one native slot/page row map and phase required')
    if indices.dtype not in (torch.int32,torch.int64) or indices.ndim!=2:
        raise ValueError('Actual integer native indices required')
    from .accel_backend import allow_sync
    with allow_sync():
        if bool((indices < -1).any().item()):raise ValueError('Only native -1 invalid sentinel is supported')
        positive_oob=indices>=native_capacity_rows
        if phase=='decode' and bool(positive_oob.any().item()):
            raise ValueError('Decode positive OOB is not an invalid sentinel')
        valid=(indices>=0)&(~positive_oob)
        keys=sorted(native_to_assembled)
        if not keys:
            if bool(valid.any().item()):raise ValueError('Valid native key lacks an assembled physical page')
            result=torch.full_like(indices,-1)
        else:
            native_keys=torch.tensor(keys,dtype=indices.dtype,device=indices.device)
            local_rows=torch.tensor([native_to_assembled[k] for k in keys],dtype=indices.dtype,device=indices.device)
            locations=torch.searchsorted(native_keys,indices.clamp_min(0))
            safe=locations.clamp_max(len(keys)-1)
            present=(locations<len(keys))&(native_keys[safe]==indices)
            if bool((valid&(~present)).any().item()):
                raise ValueError('Valid native key lacks an assembled physical page; dense fallback required')
            result=torch.where(valid,local_rows[safe],torch.full_like(indices,-1))
        oob_count=int(positive_oob.sum().item()) if phase=='prefill' else 0
    return result,dict(coordinate_system='assembled_page_rows',source_coordinate_system='native_bank_rows',
        phase=phase,native_capacity_rows=native_capacity_rows,assembled_rows=assembled_rows,
        prefill_positive_OOB_normalized_to_minus1=oob_count,
        valid_native_rows_missing_pages=0,mapping_evidence_ref=evidence_ref,
        index_multiplicity_preserved=True)
