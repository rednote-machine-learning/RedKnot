"""Position provenance is separate from private storage ownership."""
from __future__ import annotations
from dataclasses import asdict, dataclass

from ..model import PhysicalPageKey


@dataclass(frozen=True)
class PagePositionBinding:
    page_key: PhysicalPageKey
    position_variant: str
    provenance_ref: str
    owner_request_uid: str | None = None

    def __post_init__(self):
        if (type(self.page_key) is not PhysicalPageKey
                or not isinstance(self.position_variant, str) or not self.position_variant
                or not isinstance(self.provenance_ref, str) or not self.provenance_ref
                or (self.owner_request_uid is not None and
                    (not isinstance(self.owner_request_uid, str) or not self.owner_request_uid))):
            raise ValueError("Exact page, actual position variant and producer evidence required")


def validate_position_resolution(source, keys, receipt):
    """Validate what a real resolver did; do not execute or infer a transform."""
    if not isinstance(receipt, dict):
        raise ValueError("Explicit native position resolution receipt required")
    if (receipt.get("resolved_pages") != [asdict(k) for k in keys]
            or receipt.get("target_position_variant") != source["request_variant_id"]):
        raise ValueError("Position resolution belongs to different physical pages/target")
    positions = source.get("position_bindings", ())
    if (len(positions) != len(keys)
            or any(type(p) is not PagePositionBinding for p in positions)
            or tuple(p.page_key for p in positions) != tuple(keys)):
        raise ValueError("Per-page position provenance must bind the actual assembled page order")
    if receipt.get("actual_position_correction") is True:
        proof=receipt.get('position_proofs',())
        per_page=(len(proof)==len(keys) and all(p.get('native_producer_event_ref')
            and p.get('key')==asdict(k) for p,k in zip(proof,keys)))
        if not receipt.get("native_producer_event_ref") and not per_page:
            raise ValueError("Actual position correction needs native producer provenance")
    elif receipt.get("position_already_materialized") is True:
        if any(p.position_variant != source["request_variant_id"] for p in positions):
            raise ValueError("Private ownership generation does not prove target position")
    else:
        raise ValueError("Neither actual position correction nor materialized target evidence supplied")
    return receipt
