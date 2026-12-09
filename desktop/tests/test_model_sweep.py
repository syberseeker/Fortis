"""Offline wiring tests for the model-size sweep runner."""
import json

import engine
import engine.llama_engine as llama_engine
import eval.runners.model_sweep as model_sweep


def test_default_models_reads_chat_tiers_only(monkeypatch):
    from engine import model_manager

    tiers = {
        "tiny": {"size_gb": 1.0, "roles": ["chat"], "match": ["-tiny-"]},
        "coder": {"size_gb": 1.2, "roles": ["code"], "match": ["-coder-"]},
        "big": {"size_gb": 4.0, "roles": ["chat", "grc"], "match": ["-big-"]},
    }
    local = [
        {"path": "C:/m/tiny.gguf", "name": "model-tiny-q4.gguf", "size_gb": 1.0},
        {"path": "C:/m/big.gguf", "name": "model-big-q4.gguf", "size_gb": 4.0},
        {"path": "C:/m/coder.gguf", "name": "model-coder-q4.gguf", "size_gb": 1.2},
    ]
    monkeypatch.setattr(model_manager, "TIERS", tiers)
    monkeypatch.setattr(model_manager, "list_local_models", lambda: local)

    assert model_sweep.default_models() == ["tiny", "big"]


def _dataset():
    return {
        "schema_version": "1.0",
        "items": [
            {
                "id": "d1",
                "kind": "doc_qa",
                "question": "What SSH version is configured?",
                "source_docs": ["firewall-config.txt"],
                "evidence_anchors": [],
                "gold_claims": [],
                "gold_control_ids": [{"framework": "NIST_CSF", "control_id": "PR.PS"}],
                "abstention": False,
                "expected_behavior": None,
                "difficulty": "easy",
            }
        ],
    }


def test_run_model_sweep_wiring_and_state_restore(monkeypatch):
    loaded = []
    monkeypatch.setattr(
        model_sweep,
        "_resolve_models",
        lambda models: [{"id": "tiny", "path": "tiny.gguf", "size_gb": 1.0}],
    )
    monkeypatch.setattr(
        model_sweep,
        "_answer_item",
        lambda item, eid: (
            "The firewall configures SSH version 1. NIST CSF PR.PS applies.",
            {
                "user_hits": [
                    {
                        "id": "firewall-config.txt::0",
                        "text": "ip ssh version 1",
                        "metadata": {"filename": "firewall-config.txt", "chunk_index": 0},
                    }
                ],
                "framework_hits": [
                    {
                        "id": "NIST_CSF::PR.PS",
                        "text": "Platform security is managed.",
                        "metadata": {"framework": "NIST_CSF", "control_id": "PR.PS"},
                    }
                ],
            },
        ),
    )
    monkeypatch.setattr(llama_engine, "load_model", lambda path, n_ctx=None: loaded.append(path))
    monkeypatch.setattr(llama_engine, "unload", lambda: loaded.append("unload"))
    monkeypatch.setattr(
        engine,
        "get_last_usage",
        lambda: {
            "tok_per_s": 12.5,
            "ttft_ms": 300.0,
            "llm_ms": 900.0,
            "completion_tokens": 40,
        },
    )
    monkeypatch.setattr(model_sweep, "_corpus_control_ids", lambda: {"PR.PS"})
    monkeypatch.setattr(
        "eval.runners.rag_ablation._ensure_engagement", lambda eid: ("eval-eng", [])
    )
    monkeypatch.setattr(
        "eval.runners.rag_ablation._ensure_documents", lambda eid, docs, log: None
    )

    result = model_sweep.run_model_sweep(
        _dataset(), models=["tiny"], allow_stub=True, log=lambda message: None
    )

    model = result["models"][0]
    assert model["id"] == "tiny"
    assert model["aggregate"]["n_items"] == 1
    assert model["usage"]["mean_tok_per_s"] == 12.5
    assert model["usage"]["p50_llm_ms"] == 900.0
    assert model["per_item"][0]["id"] == "d1"
    assert loaded == ["tiny.gguf", "unload"]


def test_write_outputs_emits_all_artifacts(tmp_path):
    result = {
        "models": [
            {
                "id": "tiny",
                "path_basename": "tiny.gguf",
                "size_gb": 1.0,
                "aggregate": {"n_items": 1, "mean_sentence_grounded_fraction": 0.5},
                "usage": {"mean_tok_per_s": 10.0},
                "per_item": [{"id": "d1", "kind": "doc_qa"}],
            }
        ],
        "dataset_items": 1,
        "rag_level": "standard",
        "seed": 1337,
        "engagement_id": "eval-eng",
    }
    model_sweep._write_outputs(
        str(tmp_path), result, {"ok": True, "mismatched": []}, log=lambda message: None
    )
    for name in ("results.json", "results.csv", "summary.md", "manifest.json"):
        assert (tmp_path / name).is_file(), name
    with open(tmp_path / "manifest.json", encoding="utf-8") as fh:
        manifest = json.load(fh)
    assert manifest["kind"] == "model_sweep"
    assert manifest["run"]["models"][0]["id"] == "tiny"
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "LIMITATIONS" in summary
    assert "tiny.gguf" in summary
