"""
Real inference backend: llama-cpp-python on a local Qwen3.5 GGUF.

Loaded lazily — importing this module does not import llama_cpp or load
weights. The model loads on first chat call (or explicitly via load_model
from the desktop launcher / model manager), inside a lock, with a warm-up
generation so the first user message doesn't absorb load time.

Uses create_chat_completion (not raw prompt strings) so the model's chat
template is applied by llama.cpp; Qwen3.5 emits clean content without
reasoning tags at these temperatures.
"""
import asyncio
import json
import logging
import os
import re
import sys
import threading
import time
from functools import lru_cache
from typing import List, Dict, Optional, Tuple

from core.config import settings
from core.token_utils import count_tokens

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_STATE: dict = {
    "model": None, "path": None, "error": None, "loading": False,
    "offload_level": None,
}

_USAGE_LOCK = threading.Lock()
_LAST_USAGE: Optional[Dict[str, object]] = None


def get_last_usage() -> Optional[Dict[str, object]]:
    """Stats of the most recent llama completion (chat, stream, analysis).

    Last-write-wins: concurrent generations overwrite each other's record,
    which is acceptable for this single-user desktop app. Returns None
    before the first completion; never raises for consumers."""
    with _USAGE_LOCK:
        if _LAST_USAGE is None:
            return None
        return dict(_LAST_USAGE)


def _record_usage(record: Dict[str, object]) -> None:
    global _LAST_USAGE
    with _USAGE_LOCK:
        _LAST_USAGE = record


def _seed_kwargs() -> Dict[str, int]:
    if settings.seed is None:
        return {}
    return {"seed": int(settings.seed)}

_STOP_TOKENS = ["<|im_end|>", "</think>"]

# Grammar-constrained JSON for json_mode: llama.cpp compiles a generic JSON
# grammar, so the model cannot emit prose, fences or trailing commas around
# the object. A generic grammar (no schema) is used deliberately: schema
# grammars from pydantic $defs are slow to compile and fragile across
# llama-cpp-python versions, and SecurityReport validation still runs after.
_JSON_RESPONSE_FORMAT = {"type": "json_object"}


def count_tokens_exact(text: str) -> Optional[int]:
    """Token count from the loaded model's own tokenizer, or None when no
    model is loaded (or the tokenizer is unavailable). Cheap: tokenizing a
    full prompt costs milliseconds, far less than one generated token."""
    llm = _STATE.get("model")
    if llm is None:
        return None
    if not text:
        return 0
    try:
        return len(llm.tokenize(text.encode("utf-8", errors="ignore"), add_bos=False, special=True))
    except Exception:
        return None


def context_window() -> int:
    """The context size the loaded model actually has (it can be smaller than
    settings.n_ctx after the low-RAM load fallback); settings.n_ctx before a
    model is loaded."""
    llm = _STATE.get("model")
    if llm is not None:
        try:
            value = int(llm.n_ctx())
            if value > 0:
                return value
        except Exception:
            pass
    return int(settings.n_ctx)


_SCAN_CACHE: Optional[Tuple[float, Optional[str]]] = None
_SCAN_TTL_SECONDS = 5.0


def _newest_gguf_in_models_dir() -> Optional[str]:
    global _SCAN_CACHE
    now = time.monotonic()
    if _SCAN_CACHE is not None and now - _SCAN_CACHE[0] < _SCAN_TTL_SECONDS:
        return _SCAN_CACHE[1]
    newest: Optional[str] = None
    try:
        ggufs = [
            f for f in os.listdir(settings.models_dir) if f.lower().endswith(".gguf")
        ]
        if ggufs:
            name = max(
                ggufs,
                key=lambda f: os.path.getmtime(os.path.join(settings.models_dir, f)),
            )
            newest = os.path.join(settings.models_dir, name)
    except OSError:
        newest = None
    _SCAN_CACHE = (time.monotonic(), newest)
    return newest


def current_model_path() -> Optional[str]:
    """Path of the model that should be used, or None if none is available.
    Priority: FORTIS_MODEL_PATH env var, then the model manager's selection,
    then the newest GGUF in the models dir. The final directory scan is cached
    briefly so per-message backend resolution doesn't stat the filesystem;
    env-var and selection changes always take effect immediately."""
    env = os.getenv("FORTIS_MODEL_PATH")
    if env and os.path.isfile(env):
        return env
    try:
        from engine.model_manager import current_selection
        sel = current_selection()
        if sel:
            return sel
    except Exception:
        pass
    return _newest_gguf_in_models_dir()


def model_status() -> Optional[str]:
    """None if a model is loaded or loadable, else a human-readable warning."""
    if _STATE["model"] is not None:
        return None
    if _STATE["error"]:
        return f"Model failed to load: {_STATE['error']}"
    if current_model_path() is None:
        return (
            "No model file found. Use the model picker in the app to download "
            "a Qwen3.5 GGUF (tiers: 0.8B / 2B / 4B / 9B), or set FORTIS_MODEL_PATH."
        )
    return None  # loadable on demand


def _backend_wheel() -> str:
    """Which llama-cpp wheel flavor is usable: "cuda" only when the installed
    build actually reports GPU offload support and the verified CUDA marker
    exists, "cpu" otherwise (including a CPU-only wheel behind a stale CUDA
    marker), "none" when there is no llama_cpp at all."""
    try:
        import llama_cpp  # noqa: F401
    except Exception:
        return "none"
    if not gpu_offload_supported():
        return "cpu"
    try:
        from engine.hardware import cuda_marker_exists
        return "cuda" if cuda_marker_exists() else "cpu"
    except Exception:
        return "cpu"


@lru_cache(maxsize=1)
def gpu_offload_supported() -> bool:
    """True only when the installed llama-cpp-python build can offload to a
    GPU. A CPU-only wheel accepts n_gpu_layers without offloading, and the
    .llama-cuda-ok marker records that a CUDA build was once installed — so
    neither is trustworthy on its own. llama.cpp 0.4.x builds can also report
    False from llama_supports_gpu_offload() while CUDA works (verified on a
    cu132 wheel: VRAM use rose 3.4 GB and generation ran ~47 tok/s), so the
    shipped backend DLLs are checked as a fallback."""
    try:
        import llama_cpp
    except Exception:
        return False
    try:
        if bool(llama_cpp.llama_supports_gpu_offload()):
            return True
    except Exception:
        pass
    try:
        lib_dir = os.path.join(os.path.dirname(llama_cpp.__file__), "lib")
        return any("cuda" in name.lower() for name in os.listdir(lib_dir))
    except Exception:
        return False


def hardware_status(hw: Optional["Hardware"] = None) -> Dict[str, object]:
    """Hardware/offload snapshot for /api/model/status. `offload` is
    "unknown" before the first load; "cpu" whenever the installed build
    cannot offload (even with an NVIDIA GPU or a stale CUDA marker) so the UI
    never claims GPU acceleration the wheel cannot deliver."""
    if hw is None:
        try:
            from engine.hardware import detect
            hw = detect()
        except Exception:
            hw = None
    supported = gpu_offload_supported()
    level = _STATE.get("offload_level")
    if not supported:
        offload = "cpu" if level is not None else "unknown"
    elif level is None:
        offload = "unknown"
    elif level >= 999:
        offload = "full"
    elif level > 0:
        offload = "partial"
    else:
        offload = "cpu"
    return {
        "vram_gb": round(getattr(hw, "vram_gb", 0.0), 1),
        "ram_gb": round(getattr(hw, "ram_gb", 0.0), 1),
        "has_nvidia": bool(getattr(hw, "has_nvidia", False)),
        "offload": offload,
        "offload_layers": 0 if not supported else level,
        "gpu_offload_supported": supported,
        "backend_wheel": _backend_wheel(),
    }


def _auto_gpu_layers(path: Optional[str] = None) -> int:
    """Chooses n_gpu_layers when settings.n_gpu_layers is -1 (auto).

    An explicit value >= 0 is passed through verbatim. With a usable CUDA
    build, full offload (999) requires free VRAM to cover the model file plus
    an estimated KV cache of kv_gb = (n_ctx / 8192) * model_gb * 0.35 with a
    0.5 GB safety margin; otherwise a proportional layer count
    max(1, int(999 * free_vram / (model_gb + kv_gb))) clamped to 95% is used
    (llama.cpp scales its numeric layer parameter against the true layer
    count, so a fraction of 999 offloads roughly that fraction of layers).
    Without CUDA this is always 0.
    """
    try:
        if settings.n_gpu_layers >= 0:
            return settings.n_gpu_layers
        if not gpu_offload_supported():
            return 0
        from engine.hardware import can_use_cuda, free_vram_gb
        if not can_use_cuda():
            return 0
        if path is None:
            path = current_model_path()
        model_gb = _model_size_gb(path)
        kv_gb = (settings.n_ctx / 8192.0) * model_gb * 0.35
        need_gb = model_gb + kv_gb
        free_gb = free_vram_gb()
        if free_gb >= need_gb + 0.5:
            return 999
        fraction = max(0.0, min(0.95, free_gb / need_gb if need_gb > 0 else 0.0))
        return max(1, int(999 * fraction))
    except Exception:
        return 0


def _model_size_gb(path: Optional[str]) -> float:
    """GGUF size in GiB; 0.0 when the file is missing/unreadable."""
    if not path:
        return 0.0
    try:
        return os.path.getsize(path) / (1024 ** 3)
    except OSError:
        return 0.0


def _resolved_threads() -> int:
    """Worker thread count for llama.cpp: settings.n_threads when set > 0,
    else the hyperthread-adjusted physical core estimate."""
    if settings.n_threads > 0:
        return settings.n_threads
    try:
        from engine.hardware import physical_core_estimate
        return physical_core_estimate()
    except Exception:
        logical = os.cpu_count() or 2
        return max(1, logical // 2 if logical >= 16 else logical)


def _oom_ladder(attempted: int) -> List[int]:
    """Fallback n_gpu_layers attempts after `attempted` fails: ~75%, ~50%,
    then CPU-only. Empty when the first attempt is already CPU."""
    if attempted <= 0:
        return []
    steps = []
    prev = attempted
    for frac in (0.75, 0.5, 0.0):
        nxt = int(attempted * frac)
        if nxt < prev:
            steps.append(nxt)
            prev = nxt
    return steps


def _memory_context() -> str:
    """Human-readable RAM summary for load-failure diagnostics."""
    try:
        import psutil

        vm = psutil.virtual_memory()
        return "free RAM: %.1f GB / %.1f GB" % (vm.available / (1024 ** 3), vm.total / (1024 ** 3))
    except Exception:
        try:
            import ctypes

            class _MEM(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                ]

            mem = _MEM()
            mem.dwLength = ctypes.sizeof(_MEM)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
                return "free RAM: %.1f GB / %.1f GB" % (
                    mem.ullAvailPhys / (1024 ** 3), mem.ullTotalPhys / (1024 ** 3),
                )
        except Exception:
            pass
        return "free RAM: unknown"


_MEMORY_HINT_RE = re.compile(
    r"alloc|out of memory|memory|mmap|buffer|insufficient|failed to allocate",
    re.IGNORECASE,
)


def _is_memory_load_error(e: Exception) -> bool:
    """Matches RAM/VRAM allocation failures from llama.cpp, CUDA or not."""
    return bool(_MEMORY_HINT_RE.search(str(e)))


def _construct_llama(path: str, n_ctx: int, n_gpu_layers: int, n_threads: int, n_batch: int):
    """Single construction seam (tests monkeypatch this to fake load
    failures without real weights)."""
    from llama_cpp import Llama

    return Llama(
        model_path=path,
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
        n_threads=n_threads,
        n_batch=n_batch,
        verbose=False,
    )


class _Capture(object):
    """Captures C-level stdout/stderr during Llama() construction so the real
    llama.cpp failure reason (allocation errors etc.) can be logged even with
    verbose=False. Python-level print is captured too."""

    def __enter__(self):
        import io
        import tempfile

        self._io = io
        self._buf = tempfile.TemporaryFile(mode="w+")
        self._saved_out = sys.stdout
        self._saved_err = sys.stderr
        self._saved_out_fd = os.dup(1)
        self._saved_err_fd = os.dup(2)
        sys.stdout = self._buf
        sys.stderr = self._buf
        os.dup2(self._buf.fileno(), 1)
        os.dup2(self._buf.fileno(), 2)
        return self

    def __exit__(self, *exc):
        sys.stdout = self._saved_out
        sys.stderr = self._saved_err
        os.dup2(self._saved_out_fd, 1)
        os.dup2(self._saved_err_fd, 2)
        os.close(self._saved_out_fd)
        os.close(self._saved_err_fd)
        self._buf.seek(0)
        self.text = self._buf.read()
        self._buf.close()


def _last_error_lines(captured: str, keep: int = 12) -> str:
    lines = [l.rstrip() for l in (captured or "").splitlines() if l.strip()]
    if not lines:
        return ""
    return "\n".join(lines[-keep:])


def _load_sync() -> None:
    """Blocking load. Caller must hold _LOCK."""
    path = current_model_path()
    if path is None:
        _STATE["error"] = "no model file available"
        return
    if _STATE["model"] is not None and _STATE["path"] == path:
        return  # already loaded

    n_threads = _resolved_threads()
    if not gpu_offload_supported():
        logger.info(
            "llama-cpp-python reports no GPU offload support (CPU-only wheel); "
            "inference runs on CPU. Install a CUDA-enabled wheel plus the CUDA "
            "toolkit to enable GPU acceleration."
        )
    known = _STATE.get("offload_level")
    if known is not None:
        first = known
    else:
        first = settings.n_gpu_layers
        if first == -1:
            first = _auto_gpu_layers(path)
    attempts = [first] + _oom_ladder(first)

    llm = None
    last_error: Optional[Exception] = None
    for i, n_gpu in enumerate(attempts):
        if i > 0:
            logger.warning(
                "GPU offload failed at n_gpu_layers=%d (%s); retrying with n_gpu_layers=%d",
                attempts[i - 1], last_error, n_gpu,
            )
        logger.info(
            "Loading GGUF: %s (n_gpu_layers=%s, n_ctx=%d, n_threads=%d, n_batch=%d)",
            os.path.basename(path), n_gpu, settings.n_ctx, n_threads, settings.n_batch,
        )
        t0 = time.time()
        cap_text = ""
        try:
            with _Capture() as cap:
                llm = _construct_llama(
                    path, settings.n_ctx, n_gpu, n_threads, settings.n_batch
                )
            break
        except Exception as e:
            try:
                cap_text = cap.text
            except NameError:
                pass
            last_error = e
            llm = None
            if n_gpu <= 0 or not _is_cuda_oom_error(e):
                _record_load_error(e, cap_text)
                raise
    if llm is None:
        if last_error is not None:
            raise last_error
        raise RuntimeError("model load failed")

    # warm-up so the first real message is not the compile/load hit
    try:
        llm.create_chat_completion(
            messages=[{"role": "user", "content": "OK"}],
            max_tokens=1, temperature=0.0,
        )
    except Exception:
        pass
    _STATE["model"] = llm
    _STATE["path"] = path
    _STATE["error"] = None
    _STATE["offload_level"] = n_gpu
    logger.info("Model ready in %.1fs (n_gpu_layers=%d)", time.time() - t0, n_gpu)


def _load_sync_and_record() -> None:
    """_load_sync plus failure recording; used by the RAM-fallback wrapper."""
    try:
        _load_sync()
    except Exception as e:
        _record_load_error(e)
        raise


def _load_sync_with_ram_fallback(path: str, n_threads: int) -> None:
    """Full load path with a reduced-context retry for RAM allocation
    failures (the CUDA-only OOM ladder cannot recover those)."""
    try:
        _load_sync_and_record()
        return
    except Exception as e:
        if not _is_memory_load_error(e) or settings.n_ctx <= 4096:
            raise
        reduced_ctx = min(settings.n_ctx, 4096)
        reduced_batch = min(settings.n_batch, 256)
        logger.error(
            "Model load failed (%s); %s. Retrying once with reduced context "
            "n_ctx=%d (original %d), n_batch=%d",
            e, _memory_context(), reduced_ctx, settings.n_ctx, reduced_batch,
        )
        original_ctx, original_batch = settings.n_ctx, settings.n_batch
        try:
            settings.n_ctx = reduced_ctx
            settings.n_batch = reduced_batch
            _load_sync_and_record()
            logger.warning(
                "Model loaded with reduced context n_ctx=%d — lower conversation "
                "memory; raise RAM headroom or pick a smaller tier for the full %d context.",
                reduced_ctx, original_ctx,
            )
        except Exception:
            raise
        finally:
            settings.n_ctx = original_ctx
            settings.n_batch = original_batch


def _record_load_error(e: Exception, captured: str = "") -> None:
    detail = _last_error_lines(captured)
    context = _memory_context()
    base = f"model load failed: {e} ({context})"
    _STATE["model"] = None
    _STATE["path"] = None
    _STATE["offload_level"] = None
    _STATE["error"] = f"{base}\n{detail}" if detail else base
    logger.error("%s\n%s", base, detail)


def load_model(path: Optional[str] = None, n_ctx: Optional[int] = None) -> None:
    """Explicit load (model switch in the UI). Raises on failure."""
    if path:
        os.environ["FORTIS_MODEL_PATH"] = path
    if n_ctx:
        settings.n_ctx = n_ctx
    with _LOCK:
        global _SCAN_CACHE
        _SCAN_CACHE = None
        _STATE["model"] = None
        _STATE["path"] = None
        _STATE["error"] = None
        _load_sync_with_ram_fallback(path or current_model_path() or "", _resolved_threads())


def ensure_loaded() -> None:
    with _LOCK:
        if _STATE["model"] is None:
            _load_sync_with_ram_fallback(current_model_path() or "", _resolved_threads())


def _clean(text: str) -> str:
    """Strips reasoning fences if a model emits them despite chat templating."""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    if text.strip().startswith("</think>") and "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def _extract_json_text(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = [l for l in text.splitlines() if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return text[start:end + 1]
    return text


def _complete(llm, messages, temperature, max_tokens, stream=False, extra=None):
    kwargs = dict(
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
        stop=_STOP_TOKENS,
        stream=stream,
    )
    kwargs.update(_seed_kwargs())
    if extra:
        kwargs.update(extra)
    return llm.create_chat_completion(**kwargs)


def _estimate_prompt_tokens(messages) -> int:
    return sum(count_tokens(str(m.get("content", ""))) for m in messages)


def _usage_record(
    prompt_tokens, completion_tokens, estimated, llm_ms, ttft_ms, temperature
) -> Dict[str, object]:
    total = (
        None
        if prompt_tokens is None or completion_tokens is None
        else int(prompt_tokens) + int(completion_tokens)
    )
    tok_per_s = None
    if completion_tokens and llm_ms and llm_ms > 0:
        tok_per_s = round(float(completion_tokens) / (llm_ms / 1000.0), 2)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total,
        "estimated": bool(estimated),
        "llm_ms": round(llm_ms, 1),
        "ttft_ms": None if ttft_ms is None else round(ttft_ms, 1),
        "tok_per_s": tok_per_s,
        "model": _STATE.get("path"),
        "temperature": temperature,
        "seed": settings.seed,
    }


async def chat(
    messages: List[Dict[str, str]],
    temperature: float = 0.2,
    json_mode: bool = False,
    max_tokens: int | None = None,
) -> str:
    ensure_loaded()
    llm = _STATE["model"]
    loop = asyncio.get_running_loop()
    # Resolve the default outside the executor closure: assigning to
    # max_tokens inside run() would make it a closure-local name and the
    # first read would raise UnboundLocalError.
    limit = max_tokens if max_tokens is not None else (3072 if json_mode else settings.chat_max_tokens)

    def run() -> str:
        t0 = time.perf_counter()
        if json_mode:
            try:
                out = _complete(
                    llm, messages, temperature, limit,
                    extra={"response_format": _JSON_RESPONSE_FORMAT},
                )
            except TypeError:
                # Older llama-cpp-python (or a test double) without
                # response_format: fall back to unconstrained generation;
                # _extract_json_text + the analysis retry still apply.
                out = _complete(llm, messages, temperature, limit)
        else:
            out = _complete(llm, messages, temperature, limit)
        llm_ms = (time.perf_counter() - t0) * 1000.0
        content = out["choices"][0]["message"].get("content", "") or ""
        content = _clean(content)
        usage = out.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        estimated = prompt_tokens is None or completion_tokens is None
        if estimated:
            prompt_tokens = _estimate_prompt_tokens(messages)
            completion_tokens = count_tokens(content)
        _record_usage(
            _usage_record(prompt_tokens, completion_tokens, estimated, llm_ms, None, temperature)
        )
        if json_mode:
            content = _extract_json_text(content)
        return content

    return await loop.run_in_executor(None, run)


async def chat_stream(
    messages: List[Dict[str, str]], temperature: float = 0.2,
    max_tokens: int | None = None,
):
    ensure_loaded()
    llm = _STATE["model"]
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    limit = max_tokens if max_tokens is not None else settings.chat_max_tokens

    def run():
        try:
            t0 = time.perf_counter()
            ttft_ms: Optional[float] = None
            pieces: List[str] = []
            usage: Dict[str, object] = {}
            try:
                stream = _complete(
                    llm, messages, temperature, limit, stream=True,
                    extra={"stream_options": {"include_usage": True}},
                )
            except TypeError:
                stream = _complete(llm, messages, temperature, limit, stream=True)
            in_reasoning = False
            for part in stream:
                if not usage and part.get("usage"):
                    usage.update(part["usage"])
                choices = part.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta", {})
                piece = delta.get("content") or ""
                reasoning = delta.get("reasoning_content") or ""
                if piece and "</think>" in piece:
                    piece = piece.split("</think>")[-1]
                if piece:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    pieces.append(piece)
                    loop.call_soon_threadsafe(queue.put_nowait, ("t", piece))
                elif reasoning and not in_reasoning:
                    in_reasoning = True  # suppress reasoning from the UI stream
            llm_ms = (time.perf_counter() - t0) * 1000.0
            prompt_tokens = usage.get("prompt_tokens")
            completion_tokens = usage.get("completion_tokens")
            estimated = prompt_tokens is None or completion_tokens is None
            if estimated:
                prompt_tokens = _estimate_prompt_tokens(messages)
                completion_tokens = sum(count_tokens(p) for p in pieces)
            _record_usage(
                _usage_record(prompt_tokens, completion_tokens, estimated, llm_ms, ttft_ms, temperature)
            )
            loop.call_soon_threadsafe(queue.put_nowait, ("done", ""))
        except Exception as e:
            loop.call_soon_threadsafe(queue.put_nowait, ("error", str(e)))

    threading.Thread(target=run, daemon=True).start()
    while True:
        kind, payload = await queue.get()
        if kind == "t":
            yield payload
        elif kind == "error":
            raise RuntimeError(payload)
        else:
            break


def _is_cuda_oom_error(e: Exception) -> bool:
    text = str(e).lower()
    return any(
        k in text
        for k in (
            "out of memory",
            "cuda_error",
            "cudaerror",
            "failed to allocate",
            "ggml_backend_cuda_buffer",
        )
    )


def unload() -> None:
    with _LOCK:
        global _SCAN_CACHE
        _SCAN_CACHE = None
        _STATE["model"] = None
        _STATE["path"] = None
        _STATE["error"] = None
        _STATE["offload_level"] = None
