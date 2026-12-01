from datetime import datetime, timezone
from pathlib import Path
import json

def build_tokenized_manifest(
    *,
    config_hash: str,
    tokenizer_vocab_size: int,
    dtype: str,
    train_stats: dict,
    val_stats: dict,
) -> dict:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_hash": config_hash,
        "tokenizer_vocab_size": tokenizer_vocab_size,
        "dtype": dtype,
        "train": train_stats,
        "val": val_stats,
    }

def write_tokenized_manifest(base_dir: Path, manifest: dict) -> None:
    path = base_dir / "tokenized" / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")