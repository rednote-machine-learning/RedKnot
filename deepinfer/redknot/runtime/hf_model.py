"""HuggingFace Hub model and tokenizer path resolver for RedKnot-MLA.

Defaults to loading DeepSeek-V4.1-Flash directly from HuggingFace Hub
(``deepseek-ai/DeepSeek-V4.1-Flash``), while transparently supporting local
checkpoint directories or ``REDKNOT_MODEL_PATH`` overrides when provided.
"""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_HF_MODEL_ID = "deepseek-ai/DeepSeek-V4.1-Flash"


def default_model_spec() -> str:
    """Return the configured model spec (env override or HuggingFace repo ID)."""
    return (os.environ.get("REDKNOT_MODEL_PATH") or "").strip() or DEFAULT_HF_MODEL_ID


def is_hf_repo_id(spec: str | Path) -> bool:
    """Return True if *spec* looks like a HuggingFace Hub ``org/repo`` ID rather than a local path."""
    s = str(spec).strip()
    if not s:
        return False
    p = Path(s)
    if p.exists() or s.startswith(("/", "./", "../", "~")):
        return False
    parts = s.split("/")
    return len(parts) == 2 and all(bool(part) for part in parts)


def resolve_model_path(
    model_spec: str | Path | None = None,
    *,
    revision: str | None = None,
    local_files_only: bool | None = None,
) -> Path:
    """Resolve a HuggingFace repo ID or local checkpoint directory to a local directory with ``config.json``."""
    spec = str(model_spec).strip() if model_spec is not None and str(model_spec).strip() else default_model_spec()
    local = Path(spec).expanduser()
    if local.is_dir():
        return local.resolve()

    if not is_hf_repo_id(spec):
        raise FileNotFoundError(
            f"Model path '{spec}' does not exist locally and is not a valid HuggingFace repo ID "
            f"(expected e.g. '{DEFAULT_HF_MODEL_ID}')."
        )

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            f"huggingface_hub is required to load '{spec}' from HuggingFace Hub. "
            "Install it via `pip install huggingface_hub` or pass a local --model-path directory."
        ) from exc

    if local_files_only is None:
        local_files_only = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes")

    snapshot_dir = snapshot_download(
        repo_id=spec,
        revision=revision,
        local_files_only=local_files_only,
    )
    return Path(snapshot_dir).resolve()


def resolve_tokenizer_path(
    model_spec: str | Path | None = None,
    *,
    revision: str | None = None,
    local_files_only: bool | None = None,
) -> Path:
    """Resolve ``tokenizer.json`` from a local file/directory or directly from HuggingFace Hub."""
    env_tok = (os.environ.get("REDKNOT_TOKENIZER") or "").strip()
    if model_spec is None and env_tok:
        p = Path(env_tok).expanduser()
        if p.is_file():
            return p.resolve()

    spec = str(model_spec).strip() if model_spec is not None and str(model_spec).strip() else default_model_spec()
    local = Path(spec).expanduser()
    if local.is_file():
        return local.resolve()
    if local.is_dir():
        tok = local / "tokenizer.json"
        if tok.is_file():
            return tok.resolve()
        raise FileNotFoundError(f"tokenizer.json not found inside local model directory: {local}")

    if not is_hf_repo_id(spec):
        raise FileNotFoundError(
            f"Tokenizer/model spec '{spec}' does not exist locally and is not a valid HuggingFace repo ID "
            f"(expected e.g. '{DEFAULT_HF_MODEL_ID}')."
        )

    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            f"huggingface_hub is required to fetch tokenizer.json from '{spec}'. "
            "Install it via `pip install huggingface_hub` or set REDKNOT_TOKENIZER / --model-path."
        ) from exc

    if local_files_only is None:
        local_files_only = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes")

    tok_file = hf_hub_download(
        repo_id=spec,
        filename="tokenizer.json",
        revision=revision,
        local_files_only=local_files_only,
    )
    return Path(tok_file).resolve()
