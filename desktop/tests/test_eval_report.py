"""Offline tests for the Phase-5 evaluation report aggregator."""
import json
import os

from eval import report


def _write_run(root, name, results, manifest=None):
    run_dir = os.path.join(root, name)
    os.makedirs(run_dir)
    with open(os.path.join(run_dir, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh)
    if manifest is not None:
        with open(os.path.join(run_dir, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump(manifest, fh)
    return run_dir


def _manifest(kind):
    return {
        "kind": kind,
        "generated": "2026-12-10T00:00:00+00:00",
        "env": {
            "packages": {"llama-cpp-python": "0.3.38"},
            "backend_wheel": "cpu",
            "settings": {"seed": 1337},
            "hardware": {"vram_gb": 8.2},
        },
        "dataset": {"ok": True, "mismatched": []},
    }


def _fixture_runs(root):
    _write_run(
        root,
        "2026-ablation",
        {
            "conditions": [
                {
                    "id": "basic",
                    "aggregate": {"recall@5": 0.5, "ndcg@5": 0.4, "mrr": 0.3, "sufficiency@5": 0.7},
                    "latency": {"p50_ms": 5.0, "p95_ms": 9.0},
                }
            ]
        },
        _manifest("rag_ablation"),
    )
    _write_run(
        root,
        "2026-grounding",
        {
            "aggregate": {
                "abstention_rate_on_traps": 0.5,
                "false_abstention_rate_on_answerable": 0.02,
                "mean_sentence_grounded_fraction": 0.46,
            },
            "per_item": [],
        },
        _manifest("grounding_eval"),
    )
    _write_run(
        root,
        "2026-claims",
        {
            "aggregate": {
                "n_items": 2,
                "mean_claim_support_rate": 0.1,
                "verdict_counts": {
                    "supported": 1,
                    "not_in_evidence": 10,
                    "unsupported": 1,
                    "judge_failed": 0,
                },
            },
            "per_item": [
                {"id": "a", "n_supported": 1, "n_unsupported": 1, "n_not_in_evidence": 4, "n_unparseable": 0},
                {"id": "b", "n_supported": 2, "n_unsupported": 0, "n_not_in_evidence": 6, "n_unparseable": 0},
            ],
            "calibration": {"ran": True, "accuracy": 0.9},
            "citation_aggregate": {
                "mean_attribution_rate": 0.5,
                "mean_precision": 0.4,
                "total_fabricated": 2,
            },
            "mapping_aggregate": {
                "mean_id_precision": 0.8,
                "mean_id_f1": 0.7,
                "total_fabricated_pairs": 1,
                "demotion_confusion": {"accuracy": 1.0},
            },
            "abstention": {"n_traps": 6, "appropriate_rate": 0.5, "stage_a_agreement_rate": 0.8},
            "backend": {"judge_model": "judge.gguf"},
            "stage_a_source": "a.json",
        },
        _manifest("claim_support"),
    )
    _write_run(
        root,
        "2026-sweep",
        {
            "models": [
                {
                    "id": "4b",
                    "size_gb": 3.4,
                    "path_basename": "qwen4b.gguf",
                    "aggregate": {
                        "mean_sentence_grounded_fraction": 0.5,
                        "anchor_hit_rate": 0.3,
                    },
                    "usage": {"mean_tok_per_s": 10.0, "mean_ttft_ms": 100.0, "p50_llm_ms": 900.0},
                }
            ]
        },
        _manifest("model_sweep"),
    )
    os.makedirs(os.path.join(root, "ignored-dir"))


def test_build_report_covers_all_research_questions(tmp_path):
    runs_dir = tmp_path / "runs"
    os.makedirs(runs_dir)
    _fixture_runs(str(runs_dir))
    out_dir = tmp_path / "out"

    result = report.build_report(
        runs_dir=str(runs_dir),
        out_dir=str(out_dir),
        generated_at="2026-12-10T00:00:00+00:00",
        log=lambda message: None,
    )

    assert result["runs"] == 4
    with open(result["report_md"], encoding="utf-8") as fh:
        text = fh.read()
    for heading in ("RQ1", "RQ2", "RQ3", "RQ4", "RQ5", "RQ6", "LIMITATIONS"):
        assert heading in text, heading
    assert "basic" in text
    assert "0.5" in text
    assert "0.071" in text
    assert "0.214" in text
    assert "yes" in text
    assert os.path.isfile(result["report_csv"])
    with open(result["report_csv"], encoding="utf-8") as fh:
        header = fh.readline().strip()
    assert header == "run,kind,scope,metric,value"
    assert os.path.isfile(os.path.join(out_dir, "rq1_ablation.png"))
    assert os.path.isfile(os.path.join(out_dir, "rq2_claim_verdicts.png"))
    assert os.path.isfile(os.path.join(out_dir, "rq5_model_size.png"))


def test_build_report_is_deterministic(tmp_path):
    runs_dir = tmp_path / "runs"
    os.makedirs(runs_dir)
    _fixture_runs(str(runs_dir))
    first = report.build_report(
        str(runs_dir), str(tmp_path / "a"), generated_at="fixed", figures=False,
        log=lambda message: None,
    )
    second = report.build_report(
        str(runs_dir), str(tmp_path / "b"), generated_at="fixed", figures=False,
        log=lambda message: None,
    )
    assert open(first["report_md"], encoding="utf-8").read() == open(
        second["report_md"], encoding="utf-8"
    ).read()
    assert open(first["report_csv"], encoding="utf-8").read() == open(
        second["report_csv"], encoding="utf-8"
    ).read()


def test_build_report_handles_empty_runs_dir(tmp_path):
    runs_dir = tmp_path / "runs"
    os.makedirs(runs_dir)
    result = report.build_report(
        str(runs_dir), str(tmp_path / "out"), generated_at="fixed", figures=False,
        log=lambda message: None,
    )
    assert result["runs"] == 0
    text = open(result["report_md"], encoding="utf-8").read()
    assert "_no runs_" in text or "(no data)" in text
    assert "LIMITATIONS" in text


def test_load_runs_skips_unrecognized_and_missing(tmp_path):
    root = tmp_path / "runs"
    os.makedirs(root)
    _write_run(str(root), "unknown", {"something": 1})
    os.makedirs(os.path.join(root, "no-results"))
    os.makedirs(os.path.join(root, "broken"))
    with open(os.path.join(root, "broken", "results.json"), "w", encoding="utf-8") as fh:
        fh.write("{not json")
    assert report.load_runs(str(root)) == []
