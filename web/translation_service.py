"""Local English-to-Vietnamese post-processing for the web demo."""

from pathlib import Path
import threading

import torch


MODEL_ID = "Helsinki-NLP/opus-mt-en-vi"
MODEL_REVISION = "989c9fb9ec63987901022baf0182dcec3e149be6"
MODEL_FILES = (
    "config.json",
    "pytorch_model.bin",
    "source.spm",
    "target.spm",
    "tokenizer_config.json",
    "vocab.json",
)


class TranslationService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._resources = None

    @staticmethod
    def _load():
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError
        from transformers import MarianMTModel, MarianTokenizer

        try:
            cached = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True))
        except LocalEntryNotFoundError:
            cached = None

        if cached is None or not all((cached / filename).is_file() for filename in MODEL_FILES):
            cached = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=MODEL_FILES))

        tokenizer = MarianTokenizer.from_pretrained(cached, local_files_only=True)
        model = MarianMTModel.from_pretrained(cached, local_files_only=True, use_safetensors=False).eval()
        return tokenizer, model

    @torch.inference_mode()
    def translate(self, text: str) -> str:
        with self._lock:
            if self._resources is None:
                self._resources = self._load()
            tokenizer, model = self._resources

            token_ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)
            language_id = tokenizer.convert_tokens_to_ids(">>vie<<")
            context_size = model.config.max_position_embeddings
            chunk_size = context_size - 2
            translations = []
            for start in range(0, len(token_ids), chunk_size):
                chunk = token_ids[start : start + chunk_size]
                inputs = torch.tensor([[language_id, *chunk, tokenizer.eos_token_id]])
                result = model.generate(
                    input_ids=inputs,
                    attention_mask=torch.ones_like(inputs),
                    max_length=context_size,
                )
                translations.append(tokenizer.decode(result[0], skip_special_tokens=True))
            return " ".join(translations)

    def unload(self) -> None:
        with self._lock:
            self._resources = None
