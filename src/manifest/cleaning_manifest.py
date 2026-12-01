from datetime import datetime, timezone
from pathlib import Path
import json

from common.paths import cleaned_manifest_path, dropped_samples_dir


'''
Заметка:
    Файл manifest создает json файл манифеста стадии очистки. Сохраняет значения во время очистки.
'''


# Структура манифеста очистки
def build_cleaned_manifest(
    *,
    run_id: str,
    cleaning_rules: dict,
    cleaning_params: dict,
    written_by_lang: dict,
    planned_by_lang: dict,
    shortfalls: list[dict],
    writers: dict,
    config_hash: str,
    dedup_stats: dict | None = None,  
) -> dict:
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "config_hash": config_hash,
        "cleaning_rules": cleaning_rules,
        "cleaning_params": cleaning_params,
        "planned_chars_by_source": planned_by_lang,
        "written_chars": written_by_lang,
        "written_totals": writers,
        "shortfalls": shortfalls,
    }
    if dedup_stats:
        manifest["deduplication"] = dedup_stats  
    return manifest


# Запись файла манифеста
def write_cleaned_manifest(base: Path, manifest: dict) -> None:
    path = cleaned_manifest_path(base)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


# Записывает в отдельные файлы тексты которые были удалены во время очистки
def write_dropped_samples(base: Path, cleaners: dict) -> None:
    for lang, cleaner in cleaners.items():
        for rule, stats in cleaner.stats.items():
            if not stats.samples:
                continue
            path = dropped_samples_dir(base, lang) / f"{rule}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                for text in stats.samples:
                    f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")