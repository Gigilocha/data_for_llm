import json
from transformers import PreTrainedTokenizerFast
from common.config import get_config, get_env_settings
from common.idempotence import get_config_hash
from common.logger import get_logger
from common.paths import tokenizer_dir
from tokenizer.tokenize import run_tokenization
from manifest.tokenized_manifest import build_tokenized_manifest, write_tokenized_manifest

logger = get_logger(__name__)

def main():
    config = get_config()
    env = get_env_settings()
    
    tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir(env.output_dir))
    
    # run_tokenization возвращает статистику (train/val)
    stats = run_tokenization(tokenizer, env.output_dir, config)
    
    manifest = build_tokenized_manifest(
        config_hash=get_config_hash(config),
        tokenizer_vocab_size=tokenizer.vocab_size,
        dtype=stats["dtype"],
        train_stats=stats["train"],
        val_stats=stats["val"],
    )
    write_tokenized_manifest(env.output_dir, manifest)
    logger.info("Готово!")