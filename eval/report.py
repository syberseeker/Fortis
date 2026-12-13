"""Paper-ready aggregation of evaluation runs (Phase 5).

Scans an eval/runs directory, loads every run's results.json (+ optional
manifest.json), and emits a consolidated report.md / report.csv plus figures
grouped by research question: RAG ablation, claim grounding (Stage A/B),
citations and framework mapping, abstention, model size, and reproducibility.

Deterministic given the same inputs and a fixed generated_at. Offline, no
model loads, no network. Figure rendering is fail-safe: a matplotlib problem
degrades to a report without figures instead of failing the run.

CLI: python -m eval.report --help
"""
import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone

RUN_KINDS = ("rag_ablation", "grounding_eval", "claim_support", "model_sweep")


def _infer_kind(results):
    if not isinstance(results, dict):
        return None
    if isinstance(results.get("conditions"), list):
        return "rag_ablation"
    if isinstance(results.get("models"), list):
        return "model_sweep"
    if results.get("calibration") is not None or "stage_a_source" in results:
        return "claim_support"
    aggregate = results.get("aggregate")
    if isinstance(aggregate, dict) and (
        "abstention_rate_on_traps" in aggregate
        or "mean_sentence_grounded_fraction" in aggregate
    ):
        return "grounding_eval"
    return None


def load_runs(runs_dir):
    """Sorted list of {name, path, kind, results, manifest} for every run."""
    runs = []
    if not os.path.isdir(runs_dir):
        return runs
    for name in sorted(os.listdir(runs_dir)):
        run_dir = os.path.join(runs_dir, name)
        results_path = os.path.join(run_dir, "results.json")
        if not os.path.isfile(results_path):
            continue
        try:
            with open(results_path, "r", encoding="utf-8") as fh:
                results = json.load(fh)
        except (OSError, ValueError):
            continue
        manifest = None
        manifest_path = os.path.join(run_dir, "manifest.json")
        if os.path.isfile(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as fh:
                    manifest = json.load(fh)
            except (OSError, ValueError):
                manifest = None
        kind = (manifest or {}).get("kind") or _infer_kind(results)
        if kind not in RUN_KINDS:
            continue
        runs.append(
            {
                "name": name,
                "kind": kind,
                "results": results,
                "manifest": manifest,
            }
        )
    return runs


def _fmt(value, digits=4):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return str(round(value, digits))
    return str(value)


def _get(mapping, *path, default=None):
    current = mapping
    for key in path:
        if not isinstance(current, dict):
            return default
        current = current.get(key)
        if current is None:
            return default
    return current


def _latest(runs, kind):
    matches = [run for run in runs if run["kind"] == kind]
    return matches[-1] if matches else None


def _table(headers, rows, empty="_(no data)_"):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    if not rows:
        lines.append("| " + " | ".join([empty] + [""] * (len(headers) - 1)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return lines


def _ablation_rows(runs):
    rows = []
    for run in runs:
        if run["kind"] != "rag_ablation":
            continue
        for condition in run["results"].get("conditions") or []:
            if not isinstance(condition, dict):
                continue
            agg = condition.get("aggregate") or {}
            scoped = condition.get("aggregate_scoped") or {}
            latency = condition.get("latency") or {}
            rows.append(
                [
                    run["name"],
                    condition.get("id", "?"),
                    _fmt(_get(scoped, "doc_qa", "recall@5")),
                    _fmt(_get(scoped, "framework_qa", "recall@5")),
                    _fmt(_get(agg, "recall@5")),
                    _fmt(_get(agg, "ndcg@5")),
                    _fmt(_get(agg, "mrr")),
                    _fmt(_get(agg, "sufficiency@5")),
                    _fmt(latency.get("p50_ms"), 1),
                    _fmt(latency.get("p95_ms"), 1),
                ]
            )
    return rows


def _claim_totals(results):
    """Claim-level totals, derived from per_item when the aggregate lacks them
    (older Stage-B runs predate claim-total aggregation)."""
    totals = {"supported": 0, "unsupported": 0, "not_in_evidence": 0, "unparseable": 0}
    for entry in results.get("per_item") or []:
        if not isinstance(entry, dict) or "error" in entry or "skipped" in entry:
            continue
        totals["supported"] += int(entry.get("n_supported") or 0)
        totals["unsupported"] += int(entry.get("n_unsupported") or 0)
        totals["not_in_evidence"] += int(entry.get("n_not_in_evidence") or 0)
        totals["unparseable"] += int(entry.get("n_unparseable") or 0)
    return totals


def _claim_rows(runs):
    rows = []
    for run in runs:
        if run["kind"] != "claim_support":
            continue
        agg = run["results"].get("aggregate") or {}
        calibration = run["results"].get("calibration") or {}
        totals = _claim_totals(run["results"])
        parseable = (
            totals["supported"] + totals["unsupported"] + totals["not_in_evidence"]
        )
        contradiction = (
            round(totals["unsupported"] / parseable, 3) if parseable else None
        )
        supported_share = (
            round(totals["supported"] / parseable, 3) if parseable else None
        )
        rows.append(
            [
                run["name"],
                _fmt(_get(agg, "n_items")),
                _fmt(_get(agg, "mean_claim_support_rate"), 3),
                _fmt(totals["supported"]) if parseable else "—",
                _fmt(totals["unsupported"]) if parseable else "—",
                _fmt(contradiction),
                _fmt(supported_share),
                _fmt(_get(agg, "n_judge_failed")),
                _fmt(calibration.get("accuracy"), 3) if calibration.get("ran") else "—",
            ]
        )
    return rows


def _citation_rows(runs):
    rows = []
    for run in runs:
        if run["kind"] != "claim_support":
            continue
        citations = run["results"].get("citation_aggregate")
        mapping = run["results"].get("mapping_aggregate")
        if not citations and not mapping:
            continue
        rows.append(
            [
                run["name"],
                _fmt(_get(citations or {}, "mean_attribution_rate"), 3),
                _fmt(_get(citations or {}, "mean_precision"), 3),
                _fmt(_get(citations or {}, "total_fabricated")),
                _fmt(_get(mapping or {}, "mean_id_precision"), 3),
                _fmt(_get(mapping or {}, "mean_id_f1"), 3),
                _fmt(_get(mapping or {}, "total_fabricated_pairs")),
                _fmt(_get(mapping or {}, "demotion_confusion", "accuracy"), 3),
            ]
        )
    return rows


def _abstention_rows(runs):
    rows = []
    for run in runs:
        if run["kind"] == "grounding_eval":
            agg = run["results"].get("aggregate") or {}
            rows.append(
                [
                    run["name"],
                    "Stage A",
                    _fmt(_get(agg, "abstention_rate_on_traps"), 3),
                    _fmt(_get(agg, "false_abstention_rate_on_answerable"), 3),
                    "—",
                ]
            )
        elif run["kind"] == "claim_support":
            abstention = run["results"].get("abstention")
            if not isinstance(abstention, dict):
                continue
            rows.append(
                [
                    run["name"],
                    "Stage B judge",
                    _fmt(abstention.get("appropriate_rate"), 3),
                    "—",
                    _fmt(abstention.get("stage_a_agreement_rate"), 3),
                ]
            )
    return rows


def _sweep_rows(runs):
    rows = []
    for run in runs:
        if run["kind"] != "model_sweep":
            continue
        for model in run["results"].get("models") or []:
            agg = model.get("aggregate") or {}
            usage = model.get("usage") or {}
            rows.append(
                [
                    run["name"],
                    model.get("id", "?"),
                    _fmt(model.get("size_gb"), 2),
                    _fmt(_get(agg, "mean_sentence_grounded_fraction"), 3),
                    _fmt(_get(agg, "anchor_hit_rate"), 3),
                    _fmt(usage.get("mean_tok_per_s"), 2),
                    _fmt(usage.get("mean_ttft_ms"), 1),
                    _fmt(usage.get("p50_llm_ms"), 1),
                ]
            )
    return rows


def _reproducibility_rows(runs):
    rows = []
    for run in runs:
        manifest = run["manifest"] or {}
        env = manifest.get("env") or {}
        hardware = env.get("hardware") or {}
        dataset = manifest.get("dataset") or {}
        rows.append(
            [
                run["name"],
                run["kind"],
                manifest.get("generated") or "—",
                _get(env, "packages", "llama-cpp-python", default="—"),
                env.get("backend_wheel") or "—",
                _fmt(hardware.get("vram_gb"), 1),
                "yes" if dataset.get("ok") else ("no" if dataset else "—"),
                _fmt(_get(env, "settings", "seed")),
            ]
        )
    return rows


def _generate_markdown(runs, generated_at):
    by_kind = {kind: [run for run in runs if run["kind"] == kind] for kind in RUN_KINDS}
    lines = [
        "# Fortis evaluation report",
        "",
        "- generated: %s" % generated_at,
        "- runs: %s" % ", ".join(
            "%s=%d" % (kind, len(by_kind[kind])) for kind in RUN_KINDS
        ),
        "",
        "## RQ1 — RAG ablation (retrieval quality vs cost)",
        "",
    ]
    lines += _table(
        [
            "run", "condition", "doc recall@5 (scoped)", "framework recall@5 (scoped)",
            "merged recall@5", "ndcg@5", "mrr", "sufficiency@5", "p50 ms", "p95 ms",
        ],
        _ablation_rows(runs),
    )
    lines += [
        "",
        "Scoped columns rank doc_qa items against user-document hits and "
        "framework_qa items against framework hits, abstention traps excluded; "
        "merged columns list all document hits before any framework hit and "
        "count traps as 0. Runs before the scoped metrics show '%s'." % _fmt(None),
    ]
    lines += ["", "## RQ2 — Claim-level grounding (Stage A lexical, Stage B judged)", ""]
    lines += _table(
        [
            "run",
            "items",
            "mean support rate",
            "supported claims",
            "unsupported claims",
            "contradiction rate",
            "supported share",
            "judge failed",
            "calibration acc",
        ],
        _claim_rows(runs),
    )
    lines += [
        "",
        "Note: support rate counts advice/recommendation claims as `not_in_evidence` "
        "by rubric design; the hallucination signal is the claim-level "
        "contradiction rate (unsupported claims / parseable claims).",
        "",
        "## RQ3 — Citation correctness & framework mapping",
        "",
    ]
    lines += _table(
        [
            "run",
            "attribution rate",
            "citation precision",
            "fabricated citations",
            "map id precision",
            "map id F1",
            "fabricated pairs",
            "demoter accuracy",
        ],
        _citation_rows(runs),
    )
    lines += ["", "## RQ4 — Abstention", ""]
    lines += _table(
        ["run", "measure", "trap abstention", "false abstention", "judge/Stage-A agreement"],
        _abstention_rows(runs),
    )
    lines += ["", "## RQ5 — Model-size effects", ""]
    lines += _table(
        ["run", "model", "size GB", "grounded fraction", "anchor hit rate", "tok/s", "TTFT ms", "p50 ms"],
        _sweep_rows(runs),
    )
    lines += ["", "## RQ6 — Reproducibility panel", ""]
    lines += _table(
        ["run", "kind", "generated", "llama-cpp-python", "backend wheel", "VRAM GB", "dataset ok", "seed"],
        _reproducibility_rows(runs),
    )
    lines += [
        "",
        "## LIMITATIONS",
        "",
        "Stage-A metrics are lexical proxies (content-word overlap, anchor "
        "containment, marker-based abstention); Stage-B verdicts come from a "
        "local LLM judge and remain subjective even at temperature 0.0. "
        "Retrieval benchmarks are single-turn, so query condensation is nearly "
        "a no-op. Latency and throughput figures are machine-specific — see "
        "the reproducibility panel for backend wheel and hardware; runs on a "
        "CPU-only llama.cpp wheel are not comparable to GPU offload numbers. "
        "The golden corpus is 51 items; treat aggregate differences as "
        "indicative rather than statistically conclusive.",
        "",
    ]
    return "\n".join(lines)


def _write_csv(path, runs):
    rows = []
    for run in runs:
        name, kind, results = run["name"], run["kind"], run["results"]
        if kind == "rag_ablation":
            for condition in results.get("conditions") or []:
                for metric, value in (condition.get("aggregate") or {}).items():
                    rows.append([name, kind, condition.get("id", ""), metric, value])
                for group, agg in (condition.get("aggregate_scoped") or {}).items():
                    for metric, value in (agg or {}).items():
                        rows.append(
                            [name, kind, condition.get("id", ""), "scoped:%s:%s" % (group, metric), value]
                        )
        elif kind == "model_sweep":
            for model in results.get("models") or []:
                for metric, value in (model.get("aggregate") or {}).items():
                    rows.append([name, kind, model.get("id", ""), metric, value])
        else:
            for metric, value in (results.get("aggregate") or {}).items():
                if isinstance(value, (str, int, float)) and not isinstance(value, bool):
                    rows.append([name, kind, "", metric, value])
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["run", "kind", "scope", "metric", "value"])
        writer.writerows(rows)
    return path


def _render_figures(runs, out_dir, log):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        log("warning: matplotlib unavailable, skipping figures: %s" % exc)
        return []

    written = []

    def _save(fig, name):
        path = os.path.join(out_dir, name)
        fig.savefig(path, dpi=110, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    try:
        latest = _latest(runs, "rag_ablation")
        if latest:
            conditions = [
                c for c in latest["results"].get("conditions") or [] if isinstance(c, dict)
            ]
            labels = [c.get("id", "?") for c in conditions]
            recall = [_get(c.get("aggregate") or {}, "recall@5", default=0) for c in conditions]
            ndcg = [_get(c.get("aggregate") or {}, "ndcg@5", default=0) for c in conditions]
            if labels:
                import numpy as np

                positions = np.arange(len(labels))
                width = 0.38
                fig, ax = plt.subplots(figsize=(7, 4))
                ax.bar(positions - width / 2, recall, width, label="recall@5")
                ax.bar(positions + width / 2, ndcg, width, label="nDCG@5")
                ax.set_xticks(positions)
                ax.set_xticklabels(labels, rotation=15)
                ax.set_ylim(0, 1)
                ax.set_title("RAG ablation (latest run: %s)" % latest["name"])
                ax.legend()
                _save(fig, "rq1_ablation.png")
    except Exception as exc:
        log("warning: RQ1 figure failed: %s" % exc)

    try:
        latest = _latest(runs, "claim_support")
        if latest:
            agg = latest["results"].get("aggregate") or {}
            counts = agg.get("verdict_counts") or {}
            labels = [k for k in ("supported", "not_in_evidence", "unsupported", "judge_failed") if k in counts]
            values = [counts[k] for k in labels]
            if labels and sum(values) > 0:
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.bar(labels, values)
                ax.set_title("Claim verdicts (latest Stage-B run: %s)" % latest["name"])
                _save(fig, "rq2_claim_verdicts.png")
    except Exception as exc:
        log("warning: RQ2 figure failed: %s" % exc)

    try:
        latest = _latest(runs, "model_sweep")
        models = [
            m for m in (latest["results"].get("models") or []) if isinstance(m, dict)
        ] if latest else []
        if models:
            sizes = [m.get("size_gb") or 0 for m in models]
            quality = [
                _get(m.get("aggregate") or {}, "mean_sentence_grounded_fraction", default=0)
                for m in models
            ]
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(sizes, quality)
            for model, x, y in zip(models, sizes, quality):
                ax.annotate(model.get("path_basename") or model.get("id", "?"), (x, y), fontsize=7)
            ax.set_xlabel("size (GB)")
            ax.set_ylabel("grounded fraction")
            ax.set_title("Model-size sweep (latest run: %s)" % latest["name"])
            _save(fig, "rq5_model_size.png")
    except Exception as exc:
        log("warning: RQ5 figure failed: %s" % exc)

    return written


def build_report(runs_dir="eval/runs", out_dir=None, generated_at=None, figures=True, log=None):
    """Aggregate all runs into report.md / report.csv (+ figures); returns paths."""
    noop = lambda message: None
    log = log or noop
    generated_at = generated_at or datetime.now(timezone.utc).isoformat()
    out_dir = out_dir or os.path.join(
        "eval", "reports", datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    os.makedirs(out_dir, exist_ok=True)

    runs = load_runs(runs_dir)
    log("report: %d runs from %s" % (len(runs), runs_dir))

    report_path = os.path.join(out_dir, "report.md")
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(_generate_markdown(runs, generated_at))
    csv_path = _write_csv(os.path.join(out_dir, "report.csv"), runs)
    figure_paths = _render_figures(runs, out_dir, log) if figures else []

    return {
        "report_md": report_path,
        "report_csv": csv_path,
        "figures": figure_paths,
        "runs": len(runs),
        "out_dir": out_dir,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m eval.report",
        description="Aggregate eval/runs artifacts into a paper-ready report.",
    )
    parser.add_argument("--runs", default=os.path.join("eval", "runs"), help="runs directory")
    parser.add_argument("--out", default=None, help="output directory (default: eval/reports/<stamp>)")
    parser.add_argument("--no-figures", action="store_true", help="skip matplotlib figures")
    args = parser.parse_args(argv)

    try:
        result = build_report(
            runs_dir=args.runs,
            out_dir=args.out,
            figures=not args.no_figures,
            log=print,
        )
    except OSError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2

    print("wrote %s" % result["report_md"])
    print("wrote %s" % result["report_csv"])
    for path in result["figures"]:
        print("wrote %s" % path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
