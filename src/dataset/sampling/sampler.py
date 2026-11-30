from dataclasses import replace
import zlib

from ..cleaning.cleaner import Cleaner
from ..io.writer import Writer
from dataset.io.loader import load_documents
from dataset.cleaning.dedup import ExactDeduplicator, FuzzyDeduplicator


'''
Заметка: 

'''


# Функция семплирования
def sample_source(
    source_cfg: dict,
    lang_cfg: dict,
    lang_name: str,
    cleaner: Cleaner,
    budget_chars: int,
    train_writer: Writer,
    val_writer: Writer,
    val_split_ratio: float,
    split_salt: str,
    exact_dedup: ExactDeduplicator | None = None,
    fuzzy_dedup: FuzzyDeduplicator | None = None,
    token: str | None = None,
) -> dict[str, dict[str, int]]:

    train_chars = 0
    train_docs = 0
    val_chars = 0
    val_docs = 0

    MIN_REMAINING = max(1000, budget_chars // 1000)
    MAX_MISSES = 500
    misses = 0

    for doc in load_documents(
        lang_name=lang_name, 
        lang_cfg=lang_cfg, 
        source_cfg=source_cfg,
        token=token,
    ):
        used = train_chars + val_chars
        remaining = budget_chars - used

        if remaining < MIN_REMAINING:
            break

        text = cleaner.clean(doc.text)
        if text is None:
            continue

        # Дедупликация
        if exact_dedup is not None:
            if exact_dedup.is_duplicate(text):
                continue

        if fuzzy_dedup is not None:
            if fuzzy_dedup.is_duplicate(text):
                continue

        if len(text) > remaining:
            misses += 1
            if misses >= MAX_MISSES:
                break
            continue

        misses = 0

        bucket = zlib.crc32(f"{split_salt}{doc.id}".encode("utf-8")) % 100
        final = replace(doc, text=text)

        if bucket < val_split_ratio * 100:
            val_writer.add(final)
            val_chars += len(text)
            val_docs += 1
        else:
            train_writer.add(final)
            train_chars += len(text)
            train_docs += 1

    return {
        "train": {"chars": train_chars, "docs": train_docs},
        "val":   {"chars": val_chars,   "docs": val_docs},
    }