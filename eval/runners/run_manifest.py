"""Per-run reproducibility manifests for evaluation artifacts.

Each run directory gets a manifest.json capturing the environment snapshot
(core.telemetry.build_env_manifest), the dataset manifest verification, and
run-specific metadata. Everything is fail-safe: a manifest problem must never
break an evaluation run."""
import json
import os
from datetime import datetime, timezone


def write_run_manifest(out_dir, kind, extra=None):
    """Write manifest.json into out_dir; returns its path or None."""
    try:
        record = {
            "kind": kind,
            "generated": datetime.now(timezone.utc).isoformat(),
        }
        try:
            from core.telemetry import build_env_manifest

            record["env"] = build_env_manifest()
        except Exception:
            record["env"] = None
        try:
            from eval import dataset as dataset_io

            record["dataset"] = dataset_io.verify_manifest(dataset_io.DATASETS_DIR)
        except Exception:
            record["dataset"] = None
        if extra:
            record["run"] = extra
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "manifest.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2, sort_keys=True, ensure_ascii=False)
            fh.write("\n")
        return path
    except Exception:
        return None
