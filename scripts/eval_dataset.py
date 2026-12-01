import json

from common.config import get_env_settings
from common.paths import dataset_manifest_path, dataset_dir
from common.logger import get_logger
from dataset.evaluate import check_split


logger = get_logger(__name__)


def main():
    env = get_env_settings()
    manifest_path = dataset_manifest_path(env.output_dir)
    
    if not manifest_path.exists():
        logger.error("Манифест датасета не найден: %s", manifest_path)
        return

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    
    logger.info("Контекстное окно: %d", manifest.get("context_length", "N/A"))
    logger.info("Целевой размер (target_tokens): %d", manifest.get("target_tokens", 0))

    check_split("train", manifest, env.output_dir)
    check_split("val", manifest, env.output_dir)
    
    logger.info("Проверка завершена.")


if __name__ == "__main__":
    main()