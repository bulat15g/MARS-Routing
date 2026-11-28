"""Optional tokenizer-only loader for the local prompt template check."""

from pathlib import Path

import transformers


def load_local_tokenizer(model_path: Path):
    return transformers.AutoTokenizer.from_pretrained(
        str(model_path), trust_remote_code=True, local_files_only=True,
    )
