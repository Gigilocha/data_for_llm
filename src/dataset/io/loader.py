from typing import Iterator
import hashlib
from pathlib import Path
from datasets import load_dataset
from common.logger import get_logger
from dataset.document import Document

logger = get_logger(__name__)


'''
Заметка:
    Загрузчик - итератор, загружает по одному документу из источника данных (сеть/локально) и возвращает объект Document.
'''


# Создание ID
def _make_id(source_name: str, text: str) -> str:
    # Берем первые 1000 символов и длину, чтобы хеш был быстрым, но уникальным
    raw = f"{source_name}_{text[:1000]}_{len(text)}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()

# Загрузка документов из датасета (Итератор - по одному документу)
def load_documents(
    lang_name: str, 
    lang_cfg: dict, 
    source_cfg: dict,
    token: str | None = None,   
) -> Iterator[Document]:
    profile = lang_cfg["profile"]
    source_name = source_cfg["name"]
    kind = source_cfg.get("kind", "hf")
    text_field = source_cfg.get("text_field", "text")

    if kind == "local":
        logger.info("Загрузка локального Parquet: %s", source_name)
        path = Path(source_cfg["location"])
        
        if not path.exists():
            raise FileNotFoundError(f"Локальный файл не найден: {path}")

        try:
            ds = load_dataset("parquet", data_files=str(path), split="train")
            for idx, row in enumerate(ds):
                text = row.get(text_field)
                if not text or not isinstance(text, str):
                    continue
                yield Document(
                    id=_make_id(source_name, text),
                    text=text,
                    source=source_name,
                    language=lang_name,
                    profile=profile,
                    parent_id=None,
                )
        except Exception as e:
            logger.error("Ошибка чтения локального parquet %s: %s", source_name, e)
            raise
        return

    elif kind == "hf":
        logger.info("Загрузка HF датасета: %s", source_name)
        kwargs = {
            "path": source_cfg["location"],
            "split": source_cfg["split"],
            "revision": source_cfg["revision"],
            "streaming": True,
        }
        if token:
            kwargs["token"] = token
        if source_cfg.get("subset"):
            kwargs["name"] = source_cfg["subset"]

        try:
            ds = load_dataset(**kwargs)
        except Exception as e:
            logger.error("Ошибка загрузки %s: %s", source_name, e)
            raise

        # Для кода (stack-v3-train)
        if profile == "code":
            lang_filter = source_cfg.get("language_filter", "python")
            try:
                for repo_idx, repo in enumerate(ds):
                    for file_idx, f in enumerate(repo.get("files", [])):
                        if (f.get("language") or "").lower() != lang_filter.lower():
                            continue
                        content = f.get("content") or ""
                        if not content or not isinstance(content, str):
                            continue
                        yield Document(
                            id=_make_id(source_name, content),
                            text=content,
                            source=source_name,
                            language=lang_name,
                            profile=profile,
                            parent_id=None,
                        )
            except Exception as e:
                logger.error("Ошибка во время чтения кода из %s: %s", source_name, e)
                raise
            return

        # Для прозы
        try:
            for idx, row in enumerate(ds):
                text = row.get(text_field)
                if not text or not isinstance(text, str):
                    continue
                yield Document(
                    id=_make_id(source_name, text),
                    text=text,
                    source=source_name,
                    language=lang_name,
                    profile=profile,
                    parent_id=None,
                )
        except Exception as e:
            logger.error("Ошибка во время чтения прозы из %s: %s", source_name, e)
            raise
    else:
        raise ValueError(f"Неизвестный тип источника: {kind}")