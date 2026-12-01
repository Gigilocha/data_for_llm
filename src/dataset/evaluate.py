from pathlib import Path
import pyarrow.parquet as pq
from common.logger import get_logger
from common.paths import dataset_manifest_path, dataset_dir


logger = get_logger(__name__)


def check_split(split_name: str, manifest: dict, output_dir: Path):
    """Проверяет целостность одного сплита (train или val)."""
    logger.info("=== Проверка сплита: %s ===", split_name)
    
    split_data = manifest.get(split_name)
    if not split_data:
        logger.warning("Сплит %s отсутствует в манифесте.", split_name)
        return

    actual_tokens = split_data["actual_tokens"]
    dist = split_data["distribution"]["distribution"]
    
    # 1. Проверяем index.parquet
    index_path = dataset_dir(output_dir, split_name) / "index.parquet"
    bin_path = dataset_dir(output_dir, split_name) / "data.bin"
    
    if not index_path.exists() or not bin_path.exists():
        logger.error("Файлы для %s не найдены!", split_name)
        return

    index_table = pq.read_table(index_path, columns=["length"])
    index_total = sum(index_table["length"].to_pylist())
    
    if index_total != actual_tokens:
        logger.error("[%s] Несовпадение: в манифесте %d токенов, в index %d", split_name, actual_tokens, index_total)
    else:
        logger.info("[%s] index.parquet сходится с манифестом (%d токенов).", split_name, actual_tokens)

    # 2. Проверяем data.bin
    bin_size_bytes = bin_path.stat().st_size
    # Для int16: 1 токен = 2 байта
    bin_tokens = bin_size_bytes // 2
    
    if bin_tokens != actual_tokens:
        logger.error("[%s] Несовпадение: в манифесте %d токенов, в data.bin %d (размер %d байт)", 
                     split_name, actual_tokens, bin_tokens, bin_size_bytes)
    else:
        logger.info("[%s] data.bin сходится с манифестом (%d токенов).", split_name, actual_tokens)

    # 3. Выводим распределение
    logger.info("Распределение по источникам:")
    for src, stats in dist.items():
        logger.info("  - %s: %d токенов, %d документов", src, stats["tokens"], stats["docs"])
