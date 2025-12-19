from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any

from transformers import pipeline


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 128
    temperature: float = 0.7
    do_sample: bool = True


def load_text2text_model(model_id: str):
    """
    Load a text2text-generation pipeline.
    Default model should be small/lightweight.
    """
    return pipeline("text2text-generation", model=model_id)


def generate_answer(
    generator,
    prompt: str,
    cfg: GenerationConfig,
) -> str:
    """
    Run generation and return a clean string.
    """
    prompt = (prompt or "").strip()
    if not prompt:
        return ""

    result = generator(
        prompt,
        max_new_tokens=int(cfg.max_new_tokens),
        do_sample=bool(cfg.do_sample),
        temperature=float(cfg.temperature),
    )

    if isinstance(result, list) and len(result) > 0 and isinstance(result[0], dict):
        text = result[0].get("generated_text", "")
        return str(text).strip()

    return str(result).strip()
