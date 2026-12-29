"""Derive V4.1 shared-KV page geometry from live native tensor metadata.

This adapter imports neither Torch nor DeepInfer. The caller supplies the
actual V4Attention modules and their KVCache objects after native allocation.
Metadata fixtures are accepted only when explicitly marked as CPU fixtures;
they establish the adapter contract and cannot establish a native GPU layout.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import re

from ..model import ComponentSpec, HeadLayout


POSITION_POLICY = "native_positioned_packed"
_SHA256 = re.compile(r"[0-9a-fA-F]{64}\Z")


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be an actual positive integer")
    return value


def _source_evidence(evidence):
    if not isinstance(evidence, Mapping):
        raise ValueError("Native layout evidence must include source SHA256 records")
    try:
        supplied = json.loads(json.dumps(dict(evidence), allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("Native layout evidence must be JSON serializable") from exc
    hashes = supplied.get("source_sha256")
    if hashes is None and isinstance(supplied.get("source_files"), list):
        records = supplied["source_files"]
        hashes = {}
        for record in records:
            if (not isinstance(record, dict) or not isinstance(record.get("path"), str)
                    or not record["path"] or "sha256" not in record):
                raise ValueError("Each source file requires its path and SHA256")
            if record["path"] in hashes and hashes[record["path"]] != record["sha256"]:
                raise ValueError("Conflicting source SHA256 records")
            hashes[record["path"]] = record["sha256"]
    if (not isinstance(hashes, dict) or not hashes
            or any(not isinstance(path, str) or not path
                   or not isinstance(sha, str) or not _SHA256.fullmatch(sha)
                   for path, sha in hashes.items())):
        raise ValueError("Nonempty source_sha256 mapping with exact SHA256 values required")
    supplied["source_sha256"] = {path: sha.lower() for path, sha in hashes.items()}
    return supplied


def _layer_items(layers):
    if isinstance(layers, Mapping):
        items = tuple(layers.items())
    else:
        try:
            modules = tuple(layers)
            items = tuple((module.layer_idx, module) for module in modules)
        except (TypeError, AttributeError) as exc:
            raise ValueError("Supply V4Attention modules with layer_idx or an explicit layer mapping") from exc
    if not items:
        raise ValueError("At least one actual native layer is required")
    seen = set()
    for layer, module in items:
        if type(layer) is not int or layer < 0 or layer in seen:
            raise ValueError("Native layer IDs must be unique nonnegative integers")
        seen.add(layer)
        actual_layer = getattr(module, "layer_idx", layer)
        if actual_layer != layer or type(actual_layer) is not int:
            raise ValueError("Layer mapping disagrees with module.layer_idx")
    return items


def _cache_items(caches, items):
    if isinstance(caches, Mapping):
        if (any(type(layer) is not int for layer in caches)
                or set(caches) != {layer for layer, _ in items}):
            raise ValueError("Caches must match the exact requested layer group")
        return dict(caches)
    try:
        ordered = tuple(caches)
    except TypeError as exc:
        raise ValueError("Supply a cache mapping or a sequence aligned with the layer input") from exc
    if len(ordered) != len(items):
        raise ValueError("Caches must match the exact requested layer group")
    return {layer: cache for (layer, _), cache in zip(items, ordered)}


def _tensor_metadata(tensor):
    """Read storage metadata without evaluating or transferring tensor values."""
    is_torch = any(base.__module__ == "torch" and base.__name__ == "Tensor"
                   for base in type(tensor).__mro__)
    is_fixture = getattr(tensor, "__redknot_cpu_fixture__", False) is True
    if not is_torch and not is_fixture:
        raise ValueError("An actual Torch tensor or explicit CPU metadata fixture is required")
    try:
        device = str(tensor.device)
        dtype = str(tensor.dtype)
        shape = tuple(tensor.shape)
        stride = tuple(tensor.stride())
        element_size = tensor.element_size()
        offset = tensor.storage_offset()
        storage = tensor.untyped_storage()
        pointer = storage.data_ptr()
    except (AttributeError, TypeError, RuntimeError, NotImplementedError) as exc:
        raise ValueError("Native cache must expose actual shape, stride, element size and storage") from exc
    if is_fixture and device != "cpu":
        raise ValueError("Metadata fixtures are CPU-only and cannot claim native GPU execution")
    if (not device or device == "meta" or not dtype
            or len(shape) != 4 or any(type(n) is not int or n <= 0 for n in shape)
            or shape[2] != 1):
        raise ValueError("V4.1 cache must have actual [blocks, rows, 1, record_width] storage")
    if (len(stride) != 4 or any(type(n) is not int or n < 0 for n in stride)
            or any(size > 1 and step == 0 for size, step in zip(shape, stride))):
        raise ValueError("Native cache strides must be nonnegative without broadcast storage axes")
    _positive_int(element_size, "Tensor element size")
    if type(offset) is not int or offset < 0 or type(pointer) is not int or pointer <= 0:
        raise ValueError("Native cache must have real allocated storage and a valid storage offset")
    storage_nbytes = None
    nbytes = getattr(storage, "nbytes", None)
    if callable(nbytes):
        storage_nbytes = nbytes()
        last_element = offset + sum((size - 1) * step for size, step in zip(shape, stride))
        if (type(storage_nbytes) is not int or storage_nbytes <= 0
                or (last_element + 1) * element_size > storage_nbytes):
            raise ValueError("Native cache view exceeds its backing storage")
    return {
        "backend_kind": "cpu_fixture" if is_fixture else "native_tensor_metadata",
        "tensor_type": f"{type(tensor).__module__}.{type(tensor).__qualname__}",
        "device": device,
        "dtype": dtype,
        "shape": list(shape),
        "stride": list(stride),
        "element_size": element_size,
        "storage_pointer": pointer,
        "storage_offset": offset,
        "storage_nbytes": storage_nbytes,
        "row_record_bytes": shape[-1] * element_size,
    }


def _alias_identity(name, metadata):
    # A shared pointer alone does not establish an identical tensor view. Bank
    # identity stays in the key even if SWA and global happen to share storage.
    return (name, metadata["backend_kind"], metadata["device"],
            metadata["storage_pointer"], metadata["storage_offset"],
            tuple(metadata["shape"]), tuple(metadata["stride"]),
            metadata["dtype"], metadata["element_size"])


def layouts_from_native(model_id, layers, caches, evidence, page_tokens=128):
    """Return authoritative ``HeadLayout`` objects for allocated V4.1 caches.

    ``layers`` is a layer-ID mapping of actual V4Attention objects, or an
    iterable of these objects carrying ``layer_idx``. ``caches`` is a mapping
    with exactly those IDs, or a sequence aligned with the input layer order.
    The module's ``use_swa`` and ``has_packed_kv`` flags identify active banks;
    each active bank must expose its actual ``swa_cache`` / ``ca_cache`` tensor.
    No HF dimensions or hard-coded record widths substitute for those tensors.

    ``evidence`` is JSON metadata with nonempty ``source_sha256={path: hash}``,
    or ``source_files=[{path, sha256}, ...]``. Each returned evidence string adds
    the live storage metadata and this adapter's source hash. A CPU fixture
    tensor must explicitly set ``__redknot_cpu_fixture__ = True`` and implement
    shape, stride(), element_size(), storage_offset(), untyped_storage(), dtype
    and device; its evidence remains labeled as a fixture.

    Exact aliases use the earliest supplied layer ID of that component. This
    only establishes ownership within the supplied group, so callers seeking
    complete model ownership must pass all native layers together.
    """
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("An exact model ID is required")
    _positive_int(page_tokens, "Page token count")
    supplied_evidence = _source_evidence(evidence)
    items = _layer_items(layers)
    by_layer = _cache_items(caches, items)
    observed = []
    aliases = {}
    for layer, module in items:
        heads = _positive_int(getattr(module, "num_heads", None), "Native query-head count")
        use_swa = getattr(module, "use_swa", None)
        has_packed = getattr(module, "has_packed_kv", None)
        if type(use_swa) is not bool or type(has_packed) is not bool or not (use_swa or has_packed):
            raise ValueError("Native module must state unambiguous active SWA/main banks")
        ratio = getattr(module, "kv_compress_ratio", None)
        if type(ratio) is not int or ratio < 0:
            raise ValueError("Native module must expose its actual nonnegative KV compression ratio")
        if has_packed:
            _positive_int(ratio, "Native global KV compression ratio")
            if page_tokens % ratio:
                raise ValueError("Page tokens must align with actual compressed KV rows")
        components = []
        cache = by_layer[layer]
        for name, active, attr, tokens_per_row in (
                ("swa", use_swa, "swa_cache", 1),
                ("global", has_packed, "ca_cache", ratio)):
            tensor = getattr(cache, attr, None)
            if not active:
                continue
            if tensor is None:
                raise ValueError(f"Layer {layer} active {name} bank has no allocated {attr}")
            metadata = _tensor_metadata(tensor)
            identity = _alias_identity(name, metadata)
            prior = aliases.get(identity)
            if prior is not None and prior[1] != tokens_per_row:
                raise ValueError("Exact native storage alias has conflicting token-to-row semantics")
            aliases[identity] = (min(layer, prior[0]) if prior else layer, tokens_per_row)
            components.append((name, tokens_per_row, metadata, identity))
        observed.append((layer, heads, ratio, use_swa, has_packed, components))

    adapter_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result = []
    for layer, heads, ratio, use_swa, has_packed, components in sorted(observed):
        specs = []
        records = []
        for name, tokens_per_row, metadata, identity in components:
            source_layer = aliases[identity][0]
            specs.append(ComponentSpec(name=name, bank=name, physical_heads=1,
                q_to_physical=(0,) * heads, head_dim=metadata["shape"][-1],
                dtype_bytes=metadata["element_size"], page_tokens=page_tokens,
                tokens_per_row=tokens_per_row, kind="kv",
                position_policy=POSITION_POLICY, source_layer=source_layer))
            records.append({"component": name, "bank": name, "source_layer": source_layer,
                            "tokens_per_row": tokens_per_row, "tensor": metadata})
        layout_evidence = json.dumps({
            "schema": "redknot-v41-native-layout-v1",
            "model_id": model_id, "layer": layer, "query_heads": heads,
            "native_flags": {"use_swa": use_swa, "has_packed_kv": has_packed,
                             "kv_compress_ratio": ratio},
            "alias_scope_layers": sorted(by_layer),
            "alias_rule": "same component, device, storage pointer/offset, shape/stride, dtype/element size",
            "position_policy": POSITION_POLICY, "components": records,
            "source_evidence": supplied_evidence,
            "adapter_source_sha256": adapter_sha,
            "model_or_kernel_execution": False,
        }, sort_keys=True, separators=(",", ":"), allow_nan=False)
        result.append(HeadLayout(model_id, layer, heads, tuple(specs), layout_evidence))
    return tuple(result)
