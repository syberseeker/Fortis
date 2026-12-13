"""
Embedding wrapper for retrieval.

Backend is pluggable via EMBEDDING_BACKEND:
- "sentence-transformers" (default): real embeddings, downloads model weights
  on first use. This is what docker-compose uses in production.
- "hash-stub": fast, deterministic, offline pseudo-embeddings with no model
  download. Not semantically meaningful -- retrieval quality is unusable for
  real work -- but lets the full upload -> retrieve -> report pipeline be
  exercised in CI/tests/dev environments without GPU or network access to
  Hugging Face. See backend/tests/.
"""
import hashlib
import logging
import os
from functools import lru_cache
from typing import List

from .config import settings
from .device_runtime import load_with_cuda_fallback, torch_cuda_ok as _torch_cuda_ok

logger = logging.getLogger(__name__)

_BACKEND = os.getenv("EMBEDDING_BACKEND", "sentence-transformers")

_resolved_device: str = ""
_cuda_broken: bool = False


def _resolve_device() -> str:
    """Pick the encode device once per process. 'cuda' only when an NVIDIA
    GPU is present AND torch reports CUDA usable. Downgrades permanently to
    'cpu' after a CUDA failure at model load or first encode (e.g. driver
    mismatch)."""
    global _resolved_device, _cuda_broken
    if _resolved_device:
        return _resolved_device
    device = "cpu"
    try:
        from engine.hardware import can_use_cuda

        if can_use_cuda() and _torch_cuda_ok() and not _cuda_broken:
            device = "cuda"
    except Exception:
        device = "cpu"
    if device == "cpu":
        logger.info("Embeddings running on CPU (no usable CUDA torch)")
    _resolved_device = device
    return device


def _demote_to_cpu() -> None:
    global _resolved_device, _cuda_broken
    _cuda_broken = True
    _resolved_device = "cpu"
    if hasattr(_load_model, "cache_clear"):
        _load_model.cache_clear()


@lru_cache(maxsize=1)
def _load_model(device: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(settings.embedding_model, device=device)


def _get_model():
    device = _resolve_device()
    return load_with_cuda_fallback(
        device, _load_model, _demote_to_cpu, logger, "Embedding model"
    )


@lru_cache(maxsize=1)
def _embedding_tokenizer():
    """The embedding model's own tokenizer (no weights), used to size chunks
    so they fit the model's input window. None for the hash-stub backend or
    when the tokenizer cannot be loaded (callers fall back to a conservative
    character estimate)."""
    if _BACKEND == "hash-stub":
        return None
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(settings.embedding_model)
    except Exception:
        logger.warning(
            "Embedding tokenizer unavailable; chunk sizes use a character estimate",
            exc_info=True,
        )
        return None


def count_embedding_tokens(text: str) -> int:
    """Tokens `text` occupies in the embedding model's input (special tokens
    excluded). Conservative character estimate when no tokenizer is loaded."""
    if not text:
        return 0
    tokenizer = _embedding_tokenizer()
    if tokenizer is None:
        from .token_utils import count_tokens_conservative

        return count_tokens_conservative(text)
    try:
        return len(tokenizer.encode(text, add_special_tokens=False, verbose=False))
    except Exception:
        from .token_utils import count_tokens_conservative

        return count_tokens_conservative(text)


def _hash_vector(text: str, dim: int = 384) -> List[float]:
    """Deterministic pseudo-embedding derived from a text hash. Same input
    always yields the same vector; unrelated to semantic content. Test/dev
    only -- see module docstring."""
    raw = hashlib.sha256(text.encode("utf-8", errors="replace")).digest()
    while len(raw) < dim:
        raw += hashlib.sha256(raw).digest()
    values = [(b / 255.0) - 0.5 for b in raw[:dim]]
    norm = sum(v * v for v in values) ** 0.5
    if norm == 0:
        return values
    return [v / norm for v in values]


def _encode(texts: List[str], model) -> List[List[float]]:
    vectors = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return vectors.tolist()


def embed_texts(texts: List[str]) -> List[List[float]]:
    if _BACKEND == "hash-stub":
        return [_hash_vector(t) for t in texts]

    model = _get_model()
    try:
        return _encode(texts, model)
    except Exception:
        if _resolved_device != "cuda":
            raise
        _demote_to_cpu()
        logger.warning(
            "CUDA encoding failed; falling back to CPU embeddings", exc_info=True
        )
        return _encode(texts, _load_model("cpu"))


def _embed_query_uncached(text: str) -> List[float]:
    if _BACKEND == "hash-stub":
        return _hash_vector(text)

    model = _get_model()
    try:
        return _encode([text], model)[0]
    except Exception:
        if _resolved_device != "cuda":
            raise
        _demote_to_cpu()
        logger.warning(
            "CUDA encoding failed; falling back to CPU embeddings", exc_info=True
        )
        return _encode([text], _load_model("cpu"))[0]


@lru_cache(maxsize=256)
def _embed_query_cached(text: str) -> tuple:
    return tuple(_embed_query_uncached(text))


def clear_query_cache() -> None:
    """Empties the query-embedding LRU; called when the framework corpus
    changes so retrieval can't serve vectors tied to stale corpus state."""
    _embed_query_cached.cache_clear()


def embed_query(text: str) -> List[float]:
    return list(_embed_query_cached(text))
