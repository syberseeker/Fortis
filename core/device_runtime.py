"""Shared device-selection and model-load primitives for the embedding and
reranker wrappers: the torch-CUDA probe and the load-with-CPU-fallback
pattern that both modules previously duplicated."""
import logging


def torch_cuda_ok() -> bool:
    """True only when the installed torch was compiled with CUDA and reports
    a usable device. Checked before choosing 'cuda' so a CPU-only torch wheel
    (common on machines with an NVIDIA GPU but the wrong wheel) does not
    produce a failed model load with a confusing traceback."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def load_with_cuda_fallback(device, load, demote, logger, what):
    """Load a model on `device`, demoting to CPU once when a CUDA load fails.

    `load` must be idempotent per device (an lru_cache'd loader works) and
    `demote` must mark the caller's state so subsequent device resolution
    picks cpu. Non-CUDA failures re-raise unchanged."""
    try:
        return load(device)
    except Exception:
        if device != "cuda":
            raise
        demote()
        logger.warning(
            "%s CUDA load failed (%s); falling back to CPU",
            what,
            device,
            exc_info=True,
        )
        return load("cpu")
