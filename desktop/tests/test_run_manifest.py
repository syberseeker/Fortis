"""Offline tests for the per-run eval manifest writer."""
import json

from eval.runners import run_manifest


def test_manifest_written_with_env_dataset_and_run(tmp_path):
    path = run_manifest.write_run_manifest(str(tmp_path), "unit_kind", {"flag": True})
    assert path is not None
    with open(path, encoding="utf-8") as fh:
        record = json.load(fh)
    assert record["kind"] == "unit_kind"
    assert record["run"] == {"flag": True}
    assert "generated" in record
    assert "env" in record
    assert "dataset" in record


def test_manifest_fails_safe_when_env_probe_raises(tmp_path, monkeypatch):
    import core.telemetry as telemetry

    def boom():
        raise RuntimeError("env probe failed")

    monkeypatch.setattr(telemetry, "build_env_manifest", boom)
    path = run_manifest.write_run_manifest(str(tmp_path), "unit_kind")
    assert path is not None
    with open(path, encoding="utf-8") as fh:
        record = json.load(fh)
    assert record["env"] is None


def test_manifest_fails_safe_when_dataset_probe_raises(tmp_path, monkeypatch):
    import eval.dataset as dataset_io

    def boom(_dir):
        raise RuntimeError("dataset probe failed")

    monkeypatch.setattr(dataset_io, "verify_manifest", boom)
    path = run_manifest.write_run_manifest(str(tmp_path), "unit_kind")
    assert path is not None
    with open(path, encoding="utf-8") as fh:
        record = json.load(fh)
    assert record["dataset"] is None
