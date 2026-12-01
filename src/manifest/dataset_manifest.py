from datetime import datetime, timezone
from pathlib import Path
import json

def build_dataset_manifest(
    *,
    config_hash: str,
    target_tokens: int,
    context_length: int,
    train_actual: int,
    train_dist: dict,
    val_actual: int,
    val_dist: dict,
) -> dict:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_hash": config_hash,
        "target_tokens": target_tokens,
        "context_length": context_length,
        "train": {
            "actual_tokens": train_actual,
            "distribution": train_dist,
        },
        "val": {
            "actual_tokens": val_actual,
            "distribution": val_dist,
        },
    }

def write_dataset_manifest(base_dir: Path, manifest: dict) -> None:
    path = base_dir / "dataset" / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")