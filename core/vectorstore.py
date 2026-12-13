import logging
import uuid
from typing import List, Dict, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from .config import settings
from . import bm25 as bm25_index
from .embeddings import embed_texts, embed_query

logger = logging.getLogger(__name__)

_client = chromadb.PersistentClient(
    path=settings.chroma_persist_dir,
    settings=ChromaSettings(anonymized_telemetry=False),
)

USER_DOCS_COLLECTION = "user_documents"
FRAMEWORKS_COLLECTION = "security_frameworks"

_user_docs = _client.get_or_create_collection(USER_DOCS_COLLECTION)
_frameworks = _client.get_or_create_collection(FRAMEWORKS_COLLECTION)


def framework_collection():
    """Public accessor for the seeded framework corpus (metadata carries
    framework + control_id); used by mapping validation in report_service."""
    return _frameworks


def _invalidate_corpus_caches() -> None:
    import importlib

    for module_name, attr in (
        ("core.analysis", "invalidate_framework_context_cache"),
        ("core.report_service", "invalidate_known_framework_pairs_cache"),
        ("core.embeddings", "clear_query_cache"),
    ):
        try:
            getattr(importlib.import_module(module_name), attr)()
        except (ImportError, AttributeError):
            pass


def _span_int(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return -1


def add_user_document_chunks(
    engagement_id: str,
    filename: str,
    chunks: List[str],
    chunk_meta: Optional[List[Dict]] = None,
) -> int:
    """chunk_meta: optional list aligned to `chunks`, each entry a dict with
    start_char/end_char/page_label from ingestion.chunk_text_enriched; the
    keys are merged into stored metadata (scalars only: ints, -1 when
    unknown, and a string page_label). None keeps metadata identical to the
    original {engagement_id, filename, chunk_index} shape."""
    if not chunks:
        return 0
    # Exact-duplicate chunks (repetitive logs, boilerplate pages) add nothing
    # to retrieval and crowd top-k with identical hits; many identical
    # vectors in the shared collection also degrade Chroma's filtered HNSW
    # search for OTHER engagements. Keep the first copy only; chunk_index
    # keeps the original position so provenance and ordering stay intact.
    seen = set()
    keep = []
    for i, chunk in enumerate(chunks):
        if chunk in seen:
            continue
        seen.add(chunk)
        keep.append(i)
    ids = [f"{engagement_id}::{filename}::{i}::{uuid.uuid4().hex[:8]}" for i in keep]
    metadatas = []
    for i in keep:
        meta = {"engagement_id": engagement_id, "filename": filename, "chunk_index": i}
        if chunk_meta is not None:
            cm = chunk_meta[i] if i < len(chunk_meta) and chunk_meta[i] else {}
            meta["start_char"] = _span_int(cm.get("start_char"))
            meta["end_char"] = _span_int(cm.get("end_char"))
            page_label = cm.get("page_label")
            meta["page_label"] = "" if page_label is None else str(page_label)
        metadatas.append(meta)
    chunks = [chunks[i] for i in keep]
    embeddings = embed_texts(chunks)
    _user_docs.add(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
    try:
        bm25_index.update(USER_DOCS_COLLECTION, engagement_id, ids, metadatas, chunks)
    except Exception:
        logger.warning("BM25 incremental update failed; marking index dirty", exc_info=True)
        bm25_index.mark_dirty(USER_DOCS_COLLECTION)
    return len(chunks)


def _exact_user_query(engagement_id: str, query_vector: List[float], top_k: int) -> List[Dict]:
    """Brute-force nearest neighbours over one engagement's vectors, in the
    collection's default squared-L2 space so distances match Chroma's."""
    import numpy as np

    got = _user_docs.get(
        where={"engagement_id": engagement_id},
        include=["embeddings", "documents", "metadatas"],
    )
    embeddings = got.get("embeddings")
    if embeddings is None or len(embeddings) == 0:
        return []
    matrix = np.asarray(embeddings, dtype=np.float32)
    vector = np.asarray(query_vector, dtype=np.float32)
    distances = ((matrix - vector) ** 2).sum(axis=1)
    order = np.argsort(distances, kind="stable")[:top_k]
    return [
        {
            "text": got["documents"][i],
            "metadata": got["metadatas"][i],
            "distance": float(distances[i]),
        }
        for i in order
    ]


def query_user_documents(engagement_id: str, query: str, top_k: int) -> List[Dict]:
    query_vector = embed_query(query)
    result = _user_docs.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        where={"engagement_id": engagement_id},
    )
    hits = _flatten(result)
    if len(hits) < top_k:
        # Filtered HNSW search can miss an engagement's vectors entirely when
        # the shared collection holds many near-identical vectors. A short
        # result is cheap to verify: engagements are small enough for an
        # exact search, and a genuinely small engagement returns all rows.
        try:
            exact = _exact_user_query(engagement_id, query_vector, top_k)
            if len(exact) > len(hits):
                logger.info(
                    "Dense search returned %d/%d hits for engagement; used exact search (%d)",
                    len(hits), top_k, len(exact),
                )
                hits = exact
        except Exception:
            logger.warning("Exact-search fallback failed", exc_info=True)
    return hits


def query_frameworks(query: str, top_k: int, framework: Optional[str] = None) -> List[Dict]:
    where = {"framework": framework} if framework else None
    result = _frameworks.query(
        query_embeddings=[embed_query(query)],
        n_results=top_k,
        where=where,
    )
    return _flatten(result)


def seed_framework_chunks(framework: str, chunks: List[Dict[str, str]], force: bool = False) -> None:
    """chunks: list of dicts with at least {"id": control_id, "text": control_text}.
    Optional keys (title, version, source_url, function, category) are carried
    through into Chroma metadata for citation/transparency in reports.
    If force=True, replaces any existing entries for this framework (used when
    loading verbatim official text over the built-in paraphrased seed)."""
    if not chunks:
        return
    existing = _frameworks.get(where={"framework": framework})
    if existing["ids"]:
        if not force:
            return  # already seeded, leave as-is
        _frameworks.delete(ids=existing["ids"])

    ids = [f"{framework}::{c['id']}" for c in chunks]
    texts = [c["text"] for c in chunks]
    metadatas = []
    for c in chunks:
        meta = {"framework": framework, "control_id": c["id"], "source_type": "built_in"}
        for optional_key in ("title", "version", "source_url", "function", "category"):
            if c.get(optional_key):
                meta[optional_key] = c[optional_key]
        metadatas.append(meta)
    embeddings = embed_texts(texts)
    _frameworks.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
    bm25_index.mark_dirty(FRAMEWORKS_COLLECTION)
    _invalidate_corpus_caches()


def load_verbatim_framework_document(framework: str, source_name: str, chunks: List[str]) -> int:
    """Ingests a user-supplied official standard document (e.g. the literal
    NIST/OWASP/CIS PDF, parsed and chunked the same way as an uploaded client
    document) as the authoritative text for `framework`, replacing any
    built-in paraphrased seed for that framework. See app/frameworks/loader.py."""
    if not chunks:
        return 0
    existing = _frameworks.get(where={"framework": framework})
    if existing["ids"]:
        _frameworks.delete(ids=existing["ids"])

    ids = [f"{framework}::verbatim::{i}::{uuid.uuid4().hex[:8]}" for i in range(len(chunks))]
    metadatas = [
        {
            "framework": framework,
            "control_id": f"{source_name} chunk {i}",
            "source_type": "verbatim_official",
            "source_name": source_name,
        }
        for i in range(len(chunks))
    ]
    embeddings = embed_texts(chunks)
    _frameworks.add(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
    bm25_index.mark_dirty(FRAMEWORKS_COLLECTION)
    _invalidate_corpus_caches()
    return len(chunks)


def get_document_chunks(engagement_id: str, filename: str) -> List[str]:
    """Returns all chunks for one uploaded file, in original order -- used by
    the map-reduce analysis pass to process a full document rather than a
    similarity-search subset."""
    result = _user_docs.get(where={"$and": [
        {"engagement_id": engagement_id}, {"filename": filename}
    ]})
    pairs = sorted(
        zip(result["metadatas"], result["documents"]),
        key=lambda p: p[0]["chunk_index"],
    )
    return [text for _, text in pairs]


def list_engagement_files(engagement_id: str) -> List[str]:
    result = _user_docs.get(where={"engagement_id": engagement_id})
    return sorted({m["filename"] for m in result["metadatas"]})


def clear_engagement(engagement_id: str) -> None:
    ids = _user_docs.get(where={"engagement_id": engagement_id})["ids"]
    if ids:
        _user_docs.delete(ids=ids)
        bm25_index.mark_dirty(USER_DOCS_COLLECTION)


def _rrf_fuse(dense_hits: List[Dict], bm25_hits: List[Dict], top_k: int, k: int) -> List[Dict]:
    """Reciprocal Rank Fusion of dense and BM25 result lists. Hits are keyed
    by (text, metadata) identity since dense hits carry no chroma id."""

    def _key(hit: Dict):
        return (hit["text"], tuple(sorted((hit["metadata"] or {}).items())))

    fused = {}
    for rank, hit in enumerate(dense_hits, start=1):
        fused.setdefault(_key(hit), {"hit": hit, "score": 0.0})
        fused[_key(hit)]["score"] += 1.0 / (k + rank)
    for rank, hit in enumerate(bm25_hits, start=1):
        fused.setdefault(_key(hit), {"hit": hit, "score": 0.0})
        fused[_key(hit)]["score"] += 1.0 / (k + rank)
    ranked = sorted(fused.values(), key=lambda entry: entry["score"], reverse=True)
    return [entry["hit"] for entry in ranked[:top_k]]


def query_user_documents_hybrid(
    engagement_id: str, query: str, top_k: int, candidate_multiplier: int = 4
) -> List[Dict]:
    """Dense retrieval fused with BM25 keyword scoring (RRF). The BM25 index
    is scoped to the engagement via a metadata getter, mirroring the dense
    where filter; incremental updates via bm25_index.update keep the index
    warm across uploads so the full-corpus rebuild stays rare. Returns the
    same shape as query_user_documents."""
    dense = query_user_documents(engagement_id, query, top_k * candidate_multiplier)

    def _getter():
        return _user_docs.get(where={"engagement_id": engagement_id})

    bm25_hits = bm25_index.search(
        USER_DOCS_COLLECTION,
        engagement_id,
        _getter,
        query,
        top_k * candidate_multiplier,
        where_pred=lambda meta: (meta or {}).get("engagement_id") == engagement_id,
    )
    return _rrf_fuse(dense, bm25_hits, top_k, settings.bm25_rrf_k)


def query_frameworks_hybrid(
    query: str, top_k: int, candidate_multiplier: int = 4, framework: Optional[str] = None
) -> List[Dict]:
    """Hybrid retrieval against the framework collection; optional framework
    filter applies to both the dense where clause and the BM25 predicate."""
    dense = query_frameworks(query, top_k * candidate_multiplier, framework=framework)

    def _pred(meta) -> bool:
        return framework is None or (meta or {}).get("framework") == framework

    def _getter():
        return _frameworks.get()

    bm25_hits = bm25_index.search(
        FRAMEWORKS_COLLECTION,
        framework or "_all",
        _getter,
        query,
        top_k * candidate_multiplier,
        where_pred=_pred,
    )
    return _rrf_fuse(dense, bm25_hits, top_k, settings.bm25_rrf_k)


def _flatten(result: Dict) -> List[Dict]:
    out = []
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    dists = result.get("distances", [[]])[0] if result.get("distances") else [None] * len(docs)
    for doc, meta, dist in zip(docs, metas, dists):
        out.append({"text": doc, "metadata": meta, "distance": dist})
    return out
