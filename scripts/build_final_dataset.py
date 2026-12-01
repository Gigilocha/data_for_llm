from transformers import PreTrainedTokenizerFast
from common.config import get_config, get_env_settings
from common.idempotence import get_config_hash
from common.logger import get_logger
from common.paths import tokenizer_dir
from dataset.final_builder import build_final_dataset
from dataset.evaluate import verify_dataset_integrity  # <--- ИМПОРТ
from manifest.dataset_manifest import build_dataset_manifest, write_dataset_manifest

logger = get_logger(__name__)

def main():
    config = get_config()
    env = get_env_settings()
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir(env.output_dir))

    total_target = config.data.target_tokens
    val_tokens = int(total_target * config.data.val_split_ratio)
    train_tokens = total_target - val_tokens

    logger.info("=== Сборка TRAIN (target: %d) ===", train_tokens)
    train_actual, train_dist = build_final_dataset(
        tokenizer, env.output_dir, "train", train_tokens,
        config.data.languages, config.data.context_length, buffer_size=10000
    )

    logger.info("=== Сборка VAL (target: %d) ===", val_tokens)
    val_actual, val_dist = build_final_dataset(
        tokenizer, env.output_dir, "val", val_tokens,
        config.data.languages, config.data.context_length, buffer_size=10000
    )

    # --- ПРОВЕРКА ЦЕЛОСТНОСТИ ---
    logger.info("=== Проверка целостности датасета ===")
    dataset_dir = env.output_dir / "dataset"
    verify_dataset_integrity(dataset_dir, "train", train_actual)
    verify_dataset_integrity(dataset_dir, "val", val_actual)

    # --- МАНИФЕСТ ---
    manifest = build_dataset_manifest(
        config_hash=get_config_hash(config),
        target_tokens=total_target,
        context_length=config.data.context_length,
        train_actual=train_actual,
        train_dist=train_dist,
        val_actual=val_actual,
        val_dist=val_dist,
    )
    write_dataset_manifest(env.output_dir, manifest)
    logger.info("Готово!")


if __name__ == "__main__":
    main()