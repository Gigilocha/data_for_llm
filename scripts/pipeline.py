import argparse
from pathlib import Path
from common.config import get_config, get_env_settings, Settings
from common.logger import get_logger
from common.idempotence import get_config_hash, should_skip_stage
from common.paths import (
    cleaned_manifest_path, 
    tokenizer_manifest_path, 
    tokenized_manifest_path, 
    dataset_manifest_path,
)

from scripts.build_cleaned import main as run_cleaned
from scripts.build_tokenizer import main as run_tokenizer
from scripts.tokenize_cleaned import main as run_tokenize
from scripts.build_final_dataset import main as run_build_dataset

logger = get_logger(__name__)

def main():
    parser = argparse.ArgumentParser(description="LLM Data Pipeline")
    parser.add_argument(
        "--stage", 
        choices=["cleaned", "tokenizer", "tokenize_data", "build_dataset", "all"], 
        default="all",
        help="Какой этап запускать"
    )
    parser.add_argument(
        "--config-dir",
        type=str,
        default=None,
        help="Путь к папке с конфигами (по умолчанию configs/)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Путь к папке output (переопределяет .env)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Показать, что будет сделано, но не запускать"
    )
    args = parser.parse_args()

    # Переопределяем окружение, если переданы аргументы
    if args.config_dir or args.output_dir:
        env = get_env_settings()
        if args.config_dir:
            env.configs_dir = Path(args.config_dir)
        if args.output_dir:
            env.output_dir = Path(args.output_dir)
        # Сбрасываем кеш конфига, чтобы он перечитался с новыми путями
        get_config.cache_clear()

    config = get_config()
    env = get_env_settings()
    current_hash = get_config_hash(config)

    logger.info("Запуск пайплайна. Этап: %s", args.stage)
    if args.dry_run:
        logger.info("РЕЖИМ DRY-RUN: скрипты не будут запущены.")

    # Проверка и запуск стадий
    stages_to_run = []
    
    if args.stage in ["cleaned", "all"]:
        if should_skip_stage(cleaned_manifest_path(env.output_dir), current_hash):
            logger.info("--- ЭТАП A: ОЧИСТКА (ПРОПУЩЕНА) ---")
        else:
            stages_to_run.append(("A: ОЧИСТКА", run_cleaned))

    if args.stage in ["tokenizer", "all"]:
        if should_skip_stage(tokenizer_manifest_path(env.output_dir), current_hash):
            logger.info("--- ЭТАП B: ТОКЕНИЗАТОР (ПРОПУЩЕНА) ---")
        else:
            stages_to_run.append(("B: ТОКЕНИЗАТОР", run_tokenizer))

    if args.stage in ["tokenize_data", "all"]:
        if should_skip_stage(tokenized_manifest_path(env.output_dir), current_hash):
            logger.info("--- ЭТАП C: ТОКЕНИЗАЦИЯ (ПРОПУЩЕНА) ---")
        else:
            stages_to_run.append(("C: ТОКЕНИЗАЦИЯ", run_tokenize))

    if args.stage in ["build_dataset", "all"]:
        if should_skip_stage(dataset_manifest_path(env.output_dir), current_hash):
            logger.info("--- ЭТАП D: ДАТАСЕТ (ПРОПУЩЕНА) ---")
        else:
            stages_to_run.append(("D: ДАТАСЕТ", run_build_dataset))

    # Запуск
    for stage_name, func in stages_to_run:
        if args.dry_run:
            logger.info("[DRY-RUN] Будет запущен этап: %s", stage_name)
        else:
            logger.info("--- ЭТАП %s ---", stage_name)
            func()

    logger.info("Пайплайн завершен!")

if __name__ == '__main__':
    main()