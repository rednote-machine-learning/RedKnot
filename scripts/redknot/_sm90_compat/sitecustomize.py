"""Route RedKnot-MLA 4-layer modules from DeepInfer-RedKnot-MLA atop an SM90 base DeepInfer engine.

Active ONLY when both REDKNOT_OVERLAY_ROOT and REDKNOT_SM90_BASE_REPO are set (e.g. on L20Y SM90
hosts where the compiled SM90 _C extension and flash_mla_sm90 engine reside in REDKNOT_SM90_BASE_REPO
while all 4 RedKnot-MLA layers execute live from DeepInfer-RedKnot-MLA in both driver and spawned CP workers).
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import sys

_OVERLAY_PREFIXES = (
    "deepinfer.redknot",
    "deepinfer.model_executor.layers.redknot_attention",
    "deepinfer.model_executor.layers.sm90.redknot_dual_bank",
    "deepinfer.npu_ops.redknot_ascend_backend",
    "deepinfer.entrypoints.redknot_gateway",
)


class _RedKnotOverlayFinder(importlib.abc.MetaPathFinder):
    def __init__(self, overlay_root: Path, base_root: Path) -> None:
        self._root = overlay_root
        self._base = base_root

    def _spec_from_root(self, root: Path, fullname: str):
        parts = fullname.split(".")
        pkg_init = root.joinpath(*parts, "__init__.py")
        if pkg_init.is_file():
            return importlib.util.spec_from_file_location(
                fullname,
                str(pkg_init),
                submodule_search_locations=[str(pkg_init.parent)],
            )
        mod_file = root.joinpath(*parts[:-1], parts[-1] + ".py")
        if mod_file.is_file():
            return importlib.util.spec_from_file_location(fullname, str(mod_file))
        return None

    def find_spec(self, fullname: str, path=None, target=None):
        if fullname in ("deepinfer", "deep_cluster"):
            return self._spec_from_root(self._base, fullname)
        if any(fullname == p or fullname.startswith(p + ".") for p in _OVERLAY_PREFIXES):
            return self._spec_from_root(self._root, fullname)
        return None


_overlay = os.environ.get("REDKNOT_OVERLAY_ROOT")
_base = os.environ.get("REDKNOT_SM90_BASE_REPO")
if _overlay and _base and Path(_overlay).is_dir() and Path(_base).is_dir():
    _finder = _RedKnotOverlayFinder(Path(_overlay), Path(_base))
    if not any(isinstance(f, _RedKnotOverlayFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _finder)
