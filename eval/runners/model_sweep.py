"""Model-size sweep runner (Phase 4).

Answers the golden QA dataset with each locally available chat model and
scores the replies with the judge-free Stage-A lexical metrics, capturing
per-call token/latency usage from the engine. Produces the size-vs-quality
and size-vs-cost curves for the evaluation report.

Guard: refuses to run when embeddings are hash-stub or the LLM backend is
stub unless allow_stub=True (wiring checks only). Stage-A lexical scores are
proxies; semantic quality requires Stage B with a separate judge.

CLI: python -m eval.runners.model_sweep --help
"""
import argparse
import asyncio
import csv
import json
import os
import statistics
import sys
import time
from datetime import datetime

from core.config import settings
from core.rag import build_chat_messages, retrieve_for_query
from eval import dataset as dataset_io
from eval.metrics import grounding as grounding_metric
from eval.runners.grounding_eval import _assert_real_llm, _corpus_control_ids

import engine

_LIMITATIONS = (
    "Stage-A scoring is lexical and judge-free (content-word overlap, anchor "
    "containment, marker-based abstention): it is a grounding proxy, not a "
    "semantic verdict, so models that paraphrase correctly can score low and "
    "models that copy evidence can score high. The corpus is small (51 "
    "single-turn items) and temperature is 0.2 unless FORTIS_SEED pins the "
    "sampler: treat size curves as indicative, not conclusive. Model identity "
    "confounds size: families, quantizations and chat templates differ across "
    "tiers, and tok/s is specific to this machine's offload configuration "
    "(see the manifest's hardware block). Retrieval quality is held constant "
    "per run but depends on the embedding backend."
)


def _resolve_models(models):
    """Tier ids or GGUF paths -> [{id, path, size_gb}] ordered smallest first."""
    from engine import model_manager

    local = model_manager.list_local_models()
    resolved = []
    for entry in models or []:
        raw = str(entry)
        if os.path.isfile(raw):
            resolved.append(
                {"id": os.path.basename(raw), "path": os.path.abspath(raw), "size_gb": 0.0}
            )
            continue
        if raw not in model_manager.TIERS:
            raise RuntimeError(
                "model %r is neither an existing .gguf file nor a tier id (tiers: %s)"
                % (raw, ", ".join(sorted(model_manager.TIERS)))
            )
        patterns = model_manager.TIERS[raw].get("match", ["-%s-" % raw, "-%s." % raw])
        match = None
        for info in local:
            name = str(info.get("name", "")).lower()
            if any(p in name for p in patterns):
                match = info
                break
        if match is None:
            raise RuntimeError(
                "tier %r is not downloaded (download it via the model picker first)" % raw
            )
        resolved.append(
            {
                "id": raw,
                "path": match["path"],
                "size_gb": model_manager.TIERS[raw].get("size_gb", 0.0),
            }
        )
    resolved.sort(key=lambda m: m["size_gb"])
    return resolved


def default_models():
    """Every locally downloaded chat-capable tier, smallest first."""
    from engine import model_manager

    ids = []
    for tier_id, tier in model_manager.TIERS.items():
        if "chat" not in (tier.get("roles") or []):
            continue
        ids.append(tier_id)
    available = []
    for tier_id in ids:
        try:
            available.extend(_resolve_models([tier_id]))
        except RuntimeError:
            continue
    available.sort(key=lambda m: m["size_gb"])
    return [m["id"] for m in available]


def _answer_item(item, engagement_id):
    """One retrieval + generation turn (monkeypatched in tests)."""
    retrieved = retrieve_for_query(engagement_id, item["question"])
    messages = build_chat_messages(
        engagement_id, item["question"], history=[], retrieved=retrieved
    )
    reply = asyncio.run(
        asyncio.wait_for(
            engine.chat(messages, temperature=0.2),
            timeout=settings.llm_call_timeout_seconds,
        )
    )
    return reply, retrieved


def _usage_stats(usages):
    rates = [u.get("tok_per_s") for u in usages if u.get("tok_per_s")]
    ttfts = [u.get("ttft_ms") for u in usages if u.get("ttft_ms") is not None]
    latencies = [u.get("llm_ms") for u in usages if u.get("llm_ms") is not None]
    latencies.sort()

    def pct(values, p):
        if not values:
            return None
        index = min(len(values) - 1, int(round(p * (len(values) - 1))))
        return round(values[index], 3)

    return {
        "mean_tok_per_s": round(statistics.fmean(rates), 3) if rates else None,
        "mean_ttft_ms": round(statistics.fmean(ttfts), 3) if ttfts else None,
        "mean_llm_ms": round(statistics.fmean(latencies), 3) if latencies else None,
        "p50_llm_ms": pct(latencies, 0.5),
        "p95_llm_ms": pct(latencies, 0.95),
        "total_completion_tokens": sum(
            int(u.get("completion_tokens") or 0) for u in usages
        ),
    }


def _run_model(model, items, engagement_id, corpus_ids, log):
    from engine import llama_engine

    saved_path = os.environ.get("FORTIS_MODEL_PATH")
    log("sweep: loading %s (%s)" % (model["id"], model["path"]))
    llama_engine.load_model(model["path"])
    per_item = []
    usages = []
    try:
        for item in items:
            started = time.perf_counter()
            try:
                reply, retrieved = _answer_item(item, engagement_id)
                usage = engine.get_last_usage() or {}
                if usage:
                    usages.append(usage)
                hits = list(retrieved["user_hits"]) + list(retrieved["framework_hits"])
                evidence = [h.get("text", "") for h in hits if h.get("text")]
                score = grounding_metric.score_item(
                    item, reply, evidence, corpus_control_ids=corpus_ids
                )
                entry = {
                    "id": item.get("id"),
                    "kind": item.get("kind"),
                    "reply_chars": len(reply or ""),
                    "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                }
                entry.update(score)
                per_item.append(entry)
                log("sweep: %s scored %s" % (model["id"], entry["id"]))
            except Exception as exc:
                per_item.append(
                    {"id": item.get("id"), "kind": item.get("kind"), "error": str(exc)}
                )
                log("sweep: %s failed %s: %s" % (model["id"], item.get("id"), exc))
    finally:
        try:
            if saved_path:
                llama_engine.load_model(saved_path)
            else:
                llama_engine.unload()
        except Exception:
            pass

    scored = [entry for entry in per_item if "error" not in entry]
    return {
        "id": model["id"],
        "path_basename": os.path.basename(model["path"]),
        "size_gb": model["size_gb"],
        "aggregate": grounding_metric.aggregate(scored),
        "usage": _usage_stats(usages),
        "per_item": per_item,
    }


def run_model_sweep(
    dataset=None,
    models=None,
    limit=None,
    engagement_id=None,
    allow_stub=False,
    rag_level=None,
    log=None,
):
    """Sweep locally available chat models over the golden QA dataset."""
    _assert_real_llm(allow_stub)
    try:
        from core import embeddings

        if embeddings._BACKEND == "hash-stub" and not allow_stub:
            raise RuntimeError(
                "embedding backend is hash-stub: quality curves would be noise. "
                "Install sentence-transformers with a real model, or pass "
                "allow_stub=True for a wiring check."
            )
    except ImportError:
        pass

    noop = lambda message: None
    log = log or noop
    if dataset is None:
        dataset = dataset_io.load_golden_dataset()
    items = list(dataset.get("items") or [])
    if limit is not None:
        items = items[: max(1, int(limit))]
    if not items:
        raise ValueError("dataset has no items to evaluate")

    resolved = _resolve_models(models if models is not None else default_models())
    if not resolved:
        raise RuntimeError("no locally downloaded chat models found to sweep")

    from eval.runners.rag_ablation import _ensure_documents, _ensure_engagement

    saved_rag_level = settings.rag_level
    if rag_level:
        settings.rag_level = rag_level
    try:
        engagement_id, created = _ensure_engagement(engagement_id)
        log("eval engagement: %s" % engagement_id)
        _ensure_documents(engagement_id, dataset_io.list_sample_docs(), log)
        corpus_ids = _corpus_control_ids()
        results = []
        for model in resolved:
            results.append(
                _run_model(model, items, engagement_id, corpus_ids, log)
            )
    finally:
        settings.rag_level = saved_rag_level

    return {
        "models": results,
        "dataset_items": len(items),
        "rag_level": saved_rag_level,
        "seed": settings.seed,
        "engagement_id": engagement_id,
    }


def _write_results_json(out_dir, result):
    path = os.path.join(out_dir, "results.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, sort_keys=True, ensure_ascii=False, indent=2)
    return path


_CSV_COLUMNS = [
    "model", "size_gb", "id", "kind", "error", "latency_ms",
    "sentence_grounded_fraction", "anchor_hit", "abstained",
    "false_abstention", "gold_citation_recall", "reply_chars",
]


def _write_results_csv(out_dir, result):
    path = os.path.join(out_dir, "results.csv")
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(_CSV_COLUMNS)
        for model in result["models"]:
            for entry in model["per_item"]:
                writer.writerow(
                    [
                        model["id"],
                        model["size_gb"],
                        entry.get("id", ""),
                        entry.get("kind", ""),
                        entry.get("error", ""),
                        entry.get("latency_ms", ""),
                        entry.get("sentence_grounded_fraction", ""),
                        entry.get("anchor_hit", ""),
                        entry.get("abstained", ""),
                        entry.get("false_abstention", ""),
                        entry.get("gold_citation_recall", ""),
                        entry.get("reply_chars", ""),
                    ]
                )
    return path


def _fmt(value):
    return "" if value is None else value


def _write_summary_md(out_dir, result, manifest_report):
    path = os.path.join(out_dir, "summary.md")
    lines = [
        "# Fortis model-size sweep",
        "",
        "- dataset items: %d" % result["dataset_items"],
        "- rag_level: %s" % result["rag_level"],
        "- seed: %s" % ("unset (random sampling)" if result["seed"] is None else result["seed"]),
        "- engagement: %s" % result["engagement_id"],
        "- manifest verification: ok=%s mismatched=%s"
        % (manifest_report.get("ok"), manifest_report.get("mismatched", [])),
        "",
        "## Models",
        "",
        "| model | size_gb | grounded_fraction | anchor_hit_rate | gold_citation_recall | false_abstention | mean_tok_per_s | mean_ttft_ms | p50_llm_ms | p95_llm_ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for model in result["models"]:
        agg = model["aggregate"]
        usage = model["usage"]
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
            % (
                model["path_basename"],
                model["size_gb"],
                _fmt(agg.get("mean_sentence_grounded_fraction")),
                _fmt(agg.get("anchor_hit_rate")),
                _fmt(agg.get("mean_gold_citation_recall")),
                _fmt(agg.get("false_abstention_rate_on_answerable")),
                _fmt(usage.get("mean_tok_per_s")),
                _fmt(usage.get("mean_ttft_ms")),
                _fmt(usage.get("p50_llm_ms")),
                _fmt(usage.get("p95_llm_ms")),
            )
        )
    lines += ["", "## LIMITATIONS", "", _LIMITATIONS, ""]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return path


def _write_outputs(out_dir, result, manifest_report, log):
    os.makedirs(out_dir, exist_ok=True)
    writers = (
        ("results.json", lambda: _write_results_json(out_dir, result)),
        ("results.csv", lambda: _write_results_csv(out_dir, result)),
        ("summary.md", lambda: _write_summary_md(out_dir, result, manifest_report)),
    )
    for label, writer in writers:
        try:
            log("wrote %s" % writer())
        except OSError as exc:
            log("warning: could not write %s: %s" % (label, exc))
    from eval.runners.run_manifest import write_run_manifest

    path = write_run_manifest(
        out_dir,
        "model_sweep",
        {
            "models": [
                {"id": m["id"], "path_basename": m["path_basename"], "size_gb": m["size_gb"]}
                for m in result.get("models") or []
            ],
            "dataset_items": result.get("dataset_items"),
            "rag_level": result.get("rag_level"),
            "seed": result.get("seed"),
        },
    )
    if path:
        log("wrote %s" % path)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m eval.runners.model_sweep",
        description="Answer the golden QA dataset with each local chat model "
        "and compare grounding proxies, latency and throughput.",
    )
    parser.add_argument(
        "--models",
        default=None,
        help="comma-separated tier ids or .gguf paths (default: all locally "
        "downloaded chat-capable tiers, smallest first)",
    )
    parser.add_argument("--limit", default=None, help="evaluate only the first N items")
    parser.add_argument("--rag-level", default=None, help="override RAG_LEVEL for this run")
    parser.add_argument(
        "--engagement", default=None, help="engagement id to reuse/create (default: the eval engagement)"
    )
    parser.add_argument("--out", default=None, help="output directory (default: eval/runs/<stamp>)")
    parser.add_argument(
        "--allow-stub", action="store_true", help="proceed with stub LLM/embeddings (wiring only)"
    )
    args = parser.parse_args(argv)

    try:
        dataset = dataset_io.load_golden_dataset()
    except (FileNotFoundError, ValueError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    try:
        manifest_report = dataset_io.verify_manifest(dataset_io.DATASETS_DIR)
    except Exception as exc:
        manifest_report = {"ok": False, "mismatched": ["verify failed: %s" % exc]}

    out_dir = args.out or os.path.join(
        "eval", "runs", datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    models = args.models.split(",") if args.models else None
    try:
        result = run_model_sweep(
            dataset,
            models=models,
            limit=int(args.limit) if args.limit else None,
            engagement_id=args.engagement,
            allow_stub=args.allow_stub,
            rag_level=args.rag_level,
            log=print,
        )
    except (RuntimeError, ValueError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2

    _write_outputs(out_dir, result, manifest_report, log=print)
    return 0


if __name__ == "__main__":
    sys.exit(main())
