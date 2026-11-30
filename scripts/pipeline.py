import io
import argparse
from pathlib import Path
import hashlib
import json

from common.config import get_config, get_env_settings
from common.logger import get_logger
from common.idempotence import get_config_hash, should_skip_stage, file_exists
from common.paths import (
    cleaned_manifest_path, 
    tokenizer_manifest_path, 
    tokenized_manifest_path, 
    dataset_manifest_path,
    tokenizer_dir 
)


# Импорты этапов
from scripts.build_cleaned import main as run_cleaned
from scripts.build_tokenizer import main as run_tokenizer
from scripts.eval_tokenizer import main as run_eval
from scripts.tokenize_cleaned import main as run_tokenize
from scripts.build_final_dataset import main as run_build_dataset


logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="LLM Data Pipeline")
    parser.add_argument(
        "--stage", 
        choices=[
            "cleaned", 
            "train_tokenizer", 
            "eval_tokenizer", 
            "tokenize_data", 
            "build_dataset", 
            "all"
        ], 
        default="all",
    )
    args = parser.parse_args()

    config = get_config()
    env = get_env_settings()
    current_hash = get_config_hash(config)

    logger.info("Запуск пайплайна. Этап: %s", args.stage)

    if should_skip_stage(cleaned_manifest_path(env.output_dir), current_hash):
        logger.info("--- ЭТАП A: ОЧИСТКА (ПРОПУЩЕНА) ---")
    else:
        logger.info("--- ЭТАП A: ОЧИСТКА ---")
        run_cleaned()

    if should_skip_stage(tokenizer_manifest_path(env.output_dir), current_hash):
        logger.info("--- ЭТАП B: ОБУЧЕНИЕ ТОКЕНИЗАТОРА (ПРОПУЩЕНА) ---")
    else:
        logger.info("--- ЭТАП B: ОБУЧЕНИЕ ТОКЕНИЗАТОРА ---")
        run_tokenizer()

    eval_path = tokenizer_dir(env.output_dir) / "evaluation.json"
    if args.stage in ["eval_tokenizer", "all"]:
        if file_exists(eval_path):
            logger.info("--- ЭТАП B.1: ОЦЕНКА ТОКЕНИЗАТОРА (ПРОПУЩЕНА) ---")
        else:
            logger.info("--- ЭТАП B.1: ОЦЕНКА ТОКЕНИЗАТОРА ---")
            run_eval()
    
    # Для токенизации проверяем манифест в tokenized/
    if should_skip_stage(tokenized_manifest_path(env.output_dir), current_hash):
        logger.info("--- ЭТАП C: ТОКЕНИЗАЦИЯ ВСЕХ ДАННЫХ (ПРОПУЩЕНА) ---")
    else:
        logger.info("--- ЭТАП C: ТОКЕНИЗАЦИЯ ВСЕХ ДАННЫХ ---")
        run_tokenize()

    if should_skip_stage(dataset_manifest_path(env.output_dir), current_hash):
        logger.info("--- ЭТАП D: СБОРКА ДАТАСЕТА (ПРОПУЩЕНА) ---")
    else:
        logger.info("--- ЭТАП D: СБОРКА ДАТАСЕТА ---")
        run_build_dataset()  

    logger.info("Пайплайн завершен!")

if __name__ == "__main__":
    main()
