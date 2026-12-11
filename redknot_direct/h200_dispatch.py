"""SM90-only guards for large expanded MoE prompt dispatches and wide GEMM offsets."""
from functools import wraps


def install_sm90_prefill_dispatch():
    install_wide_gemm_rows()
    from deep_ep import EPBuffer

    original = EPBuffer.dispatch
    if getattr(original, "_h200_sync_large_prefill", False):
        return

    @wraps(original)
    def dispatch(self, *args, **kwargs):
        if (
            kwargs.get("do_expand")
            and kwargs.get("do_cpu_sync") is False
            and (kwargs.get("num_max_tokens_per_rank") or 0) > 8192
        ):
            kwargs["do_cpu_sync"] = True
        return original(self, *args, **kwargs)

    dispatch._h200_sync_large_prefill = True
    EPBuffer.dispatch = dispatch


def install_wide_gemm_rows():
    """Use 64-bit row offsets in the SM90 grouped GEMM via a process-private copy."""
    import ast
    import importlib.util
    from pathlib import Path
    import sys
    import tempfile

    from deepinfer.model_executor.layers.sm90 import gemm

    module_name = gemm.__package__ + "._h200_wide_gemm"
    if module_name in sys.modules:
        return
    source = Path(gemm.__file__).read_bytes()
    tree = ast.parse(source)
    kernel = next(
        (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_gemm"),
        None,
    )
    if kernel is None:
        raise RuntimeError("SM90 grouped GEMM kernel is missing.")
    assignments = [
        node
        for node in ast.walk(kernel)
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "rows" for t in node.targets)
    ]
    if len(assignments) != 1:
        raise RuntimeError("Unknown SM90 GEMM row layout.")
    value = assignments[0].value
    old = ast.parse("row_start + tl.arange(0, BM)", mode="eval").body
    wide = ast.parse("(row_start + tl.arange(0, BM)).to(tl.int64)", mode="eval").body
    if ast.dump(value) == ast.dump(wide):
        return
    if ast.dump(value) != ast.dump(old):
        raise RuntimeError("Unrecognized SM90 GEMM row offset. Verify its integer width.")
    lines = source.splitlines(keepends=True)
    begin = sum(map(len, lines[: value.lineno - 1])) + value.col_offset
    end = sum(map(len, lines[: value.end_lineno - 1])) + value.end_col_offset
    patched = source[:begin] + b"(" + source[begin:end] + b").to(tl.int64)" + source[end:]
    directory = tempfile.TemporaryDirectory(prefix="redknot-sm90-")
    path = Path(directory.name) / "gemm_wide.py"
    path.write_bytes(patched)
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    module._source_directory = directory
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    gemm._gemm = module._gemm
