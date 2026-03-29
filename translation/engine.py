"""
translation/engine.py
---------------------

Lightweight translation engine using MarianMT by default.

Key Changes:
✔ MarianMT is default (CPU friendly)
✔ SeamlessM4T still available but NOT default
✔ Prevents 5GB model download
✔ Lazy loads models per language pair
"""

from __future__ import annotations
import asyncio
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────
# Result Structure
# ─────────────────────────────────────────

@dataclass
class TranslationResult:
    original_text: str
    translated_text: str
    source_language: str
    target_language: str
    latency_ms: float
    confidence: float = 1.0


# ─────────────────────────────────────────
# Base Translator
# ─────────────────────────────────────────

class BaseTranslator(ABC):

    @abstractmethod
    def translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
    ) -> TranslationResult:
        ...

    async def translate_async(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
    ) -> TranslationResult:

        loop = asyncio.get_event_loop()

        return await loop.run_in_executor(
            None,
            self.translate,
            text,
            source_lang,
            target_lang,
        )


# ─────────────────────────────────────────
# MarianMT (DEFAULT — lightweight)
# ─────────────────────────────────────────

class MarianTranslator(BaseTranslator):
    """
    Lightweight MarianMT translator.

    ✔ CPU-friendly
    ✔ ~300MB per language pair
    ✔ Fast (~50–150ms on CPU)
    """

    def __init__(self):

        self._models: dict = {}

        logger.info(
            "✅ MarianMT translator ready (lazy loading)"
        )

    def _get_model(
        self,
        src: str,
        tgt: str,
    ):

        from transformers import (
            MarianMTModel,
            MarianTokenizer,
        )

        key = f"{src}-{tgt}"

        if key not in self._models:

            model_name = f"Helsinki-NLP/opus-mt-{src}-{tgt}"

            logger.info(
                f"Loading Marian model: {model_name}"
            )

            tokenizer = MarianTokenizer.from_pretrained(
                model_name
            )

            model = MarianMTModel.from_pretrained(
                model_name
            )

            model.eval()

            self._models[key] = (
                tokenizer,
                model,
            )

        return self._models[key]

    def translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
    ) -> TranslationResult:

        import torch

        t0 = time.time()

        tokenizer, model = self._get_model(
            source_lang,
            target_lang,
        )

        src_text = f">>{target_lang}<< {text}"

        inputs = tokenizer(
            [src_text],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )

        with torch.no_grad():

            translated_ids = model.generate(
                **inputs,
                num_beams=4,
                max_new_tokens=256,
            )

        translated = tokenizer.batch_decode(
            translated_ids,
            skip_special_tokens=True,
        )[0]

        return TranslationResult(
            original_text=text,
            translated_text=translated,
            source_language=source_lang,
            target_language=target_lang,
            latency_ms=(time.time() - t0) * 1000,
        )


# ─────────────────────────────────────────
# Optional: SeamlessM4T (NOT DEFAULT)
# ─────────────────────────────────────────

class SeamlessTranslator(BaseTranslator):
    """
    Heavy translator (NOT recommended on CPU).
    Only use if GPU available.
    """

    def __init__(
        self,
        model_name="facebook/seamless-m4t-medium",
        device="cpu",
    ):

        from transformers import (
            AutoProcessor,
            SeamlessM4Tv2ForTextToText,
        )
        import torch

        logger.info(
            f"Loading SeamlessM4T ({model_name})..."
        )

        t0 = time.time()

        self._device = device

        self._processor = AutoProcessor.from_pretrained(
            model_name
        )

        self._model = SeamlessM4Tv2ForTextToText.from_pretrained(
            model_name
        )

        self._model = self._model.to(device)

        self._model.eval()

        logger.info(
            f"✅ Seamless ready in {time.time()-t0:.1f}s"
        )

    def translate(
        self,
        text,
        source_lang,
        target_lang,
    ):

        import torch

        t0 = time.time()

        inputs = self._processor(
            text=text,
            return_tensors="pt",
        )

        with torch.no_grad():

            tokens = self._model.generate(
                **inputs
            )

        translated = self._processor.batch_decode(
            tokens,
            skip_special_tokens=True,
        )[0]

        return TranslationResult(
            original_text=text,
            translated_text=translated,
            source_language=source_lang,
            target_language=target_lang,
            latency_ms=(time.time() - t0) * 1000,
        )


# ─────────────────────────────────────────
# Factory (DEFAULT = Marian)
# ─────────────────────────────────────────

class TranslationEngine:
    """
    Unified translation interface.

    DEFAULT BACKEND:
        marian  ← lightweight
    """

    def __init__(
        self,
        backend: str = "marian",
        **kwargs,
    ):

        logger.info(
            f"Using translation backend: {backend}"
        )

        if backend == "marian":

            self._translator = MarianTranslator()

        elif backend == "seamless":

            self._translator = SeamlessTranslator(
                model_name=kwargs.get(
                    "seamless_model",
                    "facebook/seamless-m4t-medium",
                ),
                device=kwargs.get(
                    "device",
                    "cpu",
                ),
            )

        else:

            raise ValueError(
                f"Unknown translation backend: {backend}"
            )

    async def translate_async(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
    ) -> TranslationResult:

        if source_lang == target_lang:

            return TranslationResult(
                original_text=text,
                translated_text=text,
                source_language=source_lang,
                target_language=target_lang,
                latency_ms=0,
            )

        return await self._translator.translate_async(
            text,
            source_lang,
            target_lang,
        )