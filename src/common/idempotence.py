import hashlib
import json
from pathlib import Path

def get_config_hash(config) -> str:
    """Считает SHA256 от текущего конфига (для skip-логики)."""
    # model_dump_json() доступен у Pydantic-моделей
    config_str = config.model_dump_json()
    return hashlib.sha256(config_str.encode()).hexdigest()

def should_skip_stage(manifest_path: Path, config_hash: str) -> bool:
    """Проверяет, можно ли пропустить этап (по наличию манифеста и совпадению хеша)."""
    if not manifest_path.exists():
        return False
        
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return manifest.get("config_hash") == config_hash
    except Exception:
        return False

def file_exists(path: Path) -> bool:
    """Проверяет, существует ли файл (для стадий без манифеста, например eval)."""
    return path.exists() and path.stat().st_size > 0