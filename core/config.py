import logging
import os
import sys

logger = logging.getLogger(__name__)

_ALLOWED_ENV_KEYS = frozenset(
    {
        "EMBEDDING_BACKEND", "EMBEDDING_MODEL", "MAX_CONTEXT_TOKENS",
        "CHUNK_SIZE_TOKENS", "CHUNK_OVERLAP_TOKENS", "TOP_K_USER_DOC",
        "TOP_K_FRAMEWORK", "HIERARCHICAL_THRESHOLD_TOKENS", "MAP_BATCH_TOKENS",
        "RAG_LEVEL", "RERANK_MODEL", "RERANK_BACKEND", "RERANK_CANDIDATE_MULTIPLIER",
        "RERANK_MIN_RAM_GB", "BM25_RRF_K", "UPLOAD_DIR", "REPORT_DIR",
        "CHROMA_PERSIST_DIR", "DB_PATH", "FORTIS_EVAL_LOG",
    }
)


def _is_allowed_env_key(key: str) -> bool:
    return key.startswith("FORTIS_") or key in _ALLOWED_ENV_KEYS


def _load_env_file() -> None:
    """Minimal .env loader so documented env overrides actually take effect;
    real environment variables always win. Only simple KEY=VALUE lines are
    parsed; existing values are never replaced. Keys that would be ignored
    are logged once so typos and legacy settings do not vanish silently."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    ignored = []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key, value = key.strip(), value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    if _is_allowed_env_key(key):
                        os.environ.setdefault(key, value)
                    else:
                        ignored.append(key)
    except (OSError, UnicodeDecodeError, ValueError):
        return
    if ignored:
        logger.warning(
            "Ignoring unsupported .env keys (typo or legacy setting?): %s",
            ", ".join(sorted(ignored)),
        )


_load_env_file()


def _env_int(name: str, default: str) -> int:
    """int(os.getenv(...)) with graceful fallback; a malformed value must not
    kill the app at import time."""
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return int(default)


def _env_float(name: str, default: str) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return float(default)


def _env_opt_int(name: str) -> "int | None":
    """Optional int: unset/blank/invalid -> None (None means 'no override')."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    try:
        return int(raw)
    except ValueError:
        return None


# Data root: everything persistent (Chroma, SQLite, uploads, reports, models)
# lives under one directory. Override with FORTIS_DATA_DIR.
def _default_data_dir() -> str:
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or os.path.expanduser("~")
        return os.path.join(base, "Fortis")
    base = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return os.path.join(base, "Fortis")


DATA_DIR = os.getenv("FORTIS_DATA_DIR", _default_data_dir())


class Settings:
    # ---- Engine (llama.cpp) ----
    # Models are GGUF files managed by engine/model_manager.py, stored under
    # DATA_DIR/models. OLLAMA_* env vars are no longer used.
    models_dir: str = os.getenv("FORTIS_MODELS_DIR", os.path.join(DATA_DIR, "models"))
    default_model_tier: str = os.getenv("FORTIS_MODEL_TIER", "auto")
    n_ctx: int = _env_int("FORTIS_N_CTX", "8192")
    n_gpu_layers: int = _env_int("FORTIS_N_GPU_LAYERS", "-1")  # -1 = engine decides
    # CPU inference tuning. -1 = auto (physical core count, hyperthreads
    # excluded). Hyperthreads hurt llama.cpp throughput; default sizing
    # assumes ~2 physical cores per 4 logical ones on desktop parts.
    n_threads: int = _env_int("FORTIS_N_THREADS", "-1")
    n_batch: int = _env_int("FORTIS_N_BATCH", "512")
    # Sampler seed for llama.cpp generation. None (default) keeps llama.cpp's
    # per-call random behavior; set FORTIS_SEED to an int for reproducible
    # evaluation runs. Applied to every llama completion (chat, stream,
    # report analysis, condensation); the warm-up call is exempt.
    seed: "int | None" = _env_opt_int("FORTIS_SEED")
    # When true, the report pipeline sizes map batches for slow backends
    # (fewer, larger LLM calls) and the UI surfaces a progress endpoint.
    # Kept as one switch so stub/test runs exercise the same code paths.
    engine_slow_backend: bool = os.getenv("FORTIS_SLOW_BACKEND", "0") == "1"

    # ---- Embeddings ----
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

    # ---- Storage ----
    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", os.path.join(DATA_DIR, "chroma"))
    upload_dir: str = os.getenv("UPLOAD_DIR", os.path.join(DATA_DIR, "uploads"))
    report_dir: str = os.getenv("REPORT_DIR", os.path.join(DATA_DIR, "reports"))
    db_path: str = os.getenv("DB_PATH", os.path.join(DATA_DIR, "engagements.sqlite3"))

    # ---- RAG budgets ----
    # Upper bound on the chat PROMPT (system + history + retrieved excerpts +
    # question). The effective budget is the smaller of this and
    # n_ctx - chat_max_tokens - a safety margin, so the reply always has room.
    max_context_tokens: int = _env_int("MAX_CONTEXT_TOKENS", "6000")
    # Hard cap on chat reply length (tokens). The prompt also asks for
    # concise answers; this cap is the backstop. Reports (json_mode) keep
    # their own larger default.
    chat_max_tokens: int = _env_int("FORTIS_CHAT_MAX_TOKENS", "1024")
    # Chunk sizes are measured in EMBEDDING-model tokens (bge-small reads at
    # most 512). 400 leaves room for the "[From file — page N]" header and,
    # at rerank time, for the query inside the cross-encoder's 512 window.
    chunk_size_tokens: int = _env_int("CHUNK_SIZE_TOKENS", "400")
    chunk_overlap_tokens: int = _env_int("CHUNK_OVERLAP_TOKENS", "60")
    top_k_user_doc: int = _env_int("TOP_K_USER_DOC", "6")
    top_k_framework: int = _env_int("TOP_K_FRAMEWORK", "4")

    # Above this many tokens of total uploaded content, report generation
    # switches from a single flat LLM pass to a map-reduce pipeline: each
    # document is analyzed in token-bounded batches (map), then the
    # candidate findings are merged, deduped, and framework-mapped in a
    # final pass (reduce). Below this, a flat pass is faster and simpler.
    hierarchical_threshold_tokens: int = _env_int("HIERARCHICAL_THRESHOLD_TOKENS", "5000")
    map_batch_tokens: int = _env_int("MAP_BATCH_TOKENS", "2800")

    # Per-call cap for analysis LLM requests. A hung local model must fail
    # the report (progress marked failed) instead of spinning forever.
    llm_call_timeout_seconds: int = _env_int("LLM_CALL_TIMEOUT_SECONDS", "600")

    # ---- RAG upgrade ----
    # Tiers: "basic" = dense-only retrieval (original behavior);
    # "standard" = + hybrid BM25/RRF, chunk enrichment, heuristic query
    # condensation (no extra LLM call); "full" = + LLM condensation.
    # Cross-encoder reranking is OPT-IN via RERANK_BACKEND (set it to
    # "sentence-transformers" to enable at full): the golden-set ablation
    # measured it lowering recall@10 (0.843 -> 0.797) and sufficiency@10
    # (0.961 -> 0.902) at ~4.4 s p50 versus ~4-6 ms, so it is off unless
    # explicitly requested.
    rag_level: str = os.getenv("RAG_LEVEL", "standard")
    rerank_model: str = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
    rerank_backend: str = os.getenv("RERANK_BACKEND", "none")  # "sentence-transformers" opts in
    rerank_candidate_multiplier: int = _env_int("RERANK_CANDIDATE_MULTIPLIER", "4")
    rerank_min_ram_gb: float = _env_float("RERANK_MIN_RAM_GB", "8")
    bm25_rrf_k: int = _env_int("BM25_RRF_K", "60")
    # Opt-in evaluation instrumentation: one JSON line per chat turn under
    # DATA_DIR/eval_log/. Off by default; when off, the telemetry hooks are
    # no-ops with zero file IO.
    eval_log: bool = os.getenv("FORTIS_EVAL_LOG", "0") == "1"


def _normalize_rag_level(value: str) -> str:
    value = (value or "").strip().lower()
    return value if value in ("basic", "standard", "full") else "standard"


settings = Settings()
settings.rag_level = _normalize_rag_level(settings.rag_level)

for d in (settings.chroma_persist_dir, settings.upload_dir, settings.report_dir, settings.models_dir):
    os.makedirs(d, exist_ok=True)
os.makedirs(os.path.dirname(settings.db_path), exist_ok=True)
