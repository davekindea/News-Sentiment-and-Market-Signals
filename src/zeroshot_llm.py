"""Zero-shot LLM financial sentiment scorer with deterministic caching (Step 4).

Supports:
- `hf_local`: Local instruction-tuned HuggingFace LLM (greedy decoding, do_sample=False)
- `openai_compat`: OpenAI-compatible API endpoint (temperature=0.0)
- `gemini`: Google Gemini API (temperature=0.0)

Outputs canonical class labels (0=negative, 1=neutral, 2=positive) and
continuous confidence-weighted polarity scores in [-1, 1].
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Iterable

import numpy as np


LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}

SYSTEM_PROMPT = (
    "You are a quantitative financial analyst. Classify the short-term investor "
    "sentiment of the given financial headline or sentence strictly as one of: "
    "'positive', 'neutral', or 'negative', along with a confidence score from 0.0 to 1.0. "
    'Respond ONLY with compact JSON: {"sentiment": "...", "confidence": 0.0}'
)


def _hash_key(backend: str, model_name: str, text: str) -> str:
    payload = f"{backend}|{model_name}|{text.strip()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _parse_llm_json(raw: str) -> tuple[int, float]:
    """Robustly extract (label_id, polarity_score) from LLM output."""
    text = raw.strip()
    match = re.search(r"\{.*?\}", text, flags=re.DOTALL)
    sentiment = "neutral"
    confidence = 0.5
    if match:
        try:
            obj = json.loads(match.group(0))
            s = str(obj.get("sentiment", "neutral")).lower().strip()
            if s in LABEL2ID:
                sentiment = s
            conf = float(obj.get("confidence", 0.7))
            confidence = float(np.clip(conf, 0.0, 1.0))
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
    else:
        lower = text.lower()
        if "positive" in lower:
            sentiment = "positive"
            confidence = 0.7
        elif "negative" in lower:
            sentiment = "negative"
            confidence = 0.7

    label_id = LABEL2ID[sentiment]
    if sentiment == "positive":
        score = confidence
    elif sentiment == "negative":
        score = -confidence
    else:
        score = 0.0
    return label_id, float(score)


class ZeroShotLLMSentiment:
    """Deterministic zero-shot LLM sentiment scorer with on-disk JSONL cache."""

    def __init__(
        self,
        backend: str = "hf_local",
        model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
        cache_path: Path | None = None,
    ) -> None:
        self.backend = backend
        self.model_name = model_name
        self.cache_path = cache_path
        self._cache: dict[str, tuple[int, float, str]] = {}
        self._pipe = None
        self._client = None

        if self.cache_path and self.cache_path.exists():
            with open(self.cache_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    self._cache[rec["key"]] = (
                        int(rec["label_id"]),
                        float(rec["score"]),
                        str(rec.get("raw", "")),
                    )

    def _ensure_backend(self) -> None:
        if self.backend == "hf_local":
            if self._pipe is None:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    dtype=torch.float32,
                )
                self._model.eval()
                self._class_token_ids = [
                    self._tokenizer.encode("Negative", add_special_tokens=False)[0],
                    self._tokenizer.encode("Neutral", add_special_tokens=False)[0],
                    self._tokenizer.encode("Positive", add_special_tokens=False)[0],
                ]
                self._pipe = True
        elif self.backend == "openai_compat":
            if self._client is None:
                from openai import OpenAI

                self._client = OpenAI(
                    api_key=os.environ.get("OPENAI_API_KEY"),
                    base_url=os.environ.get("OPENAI_BASE_URL"),
                )
        elif self.backend == "gemini":
            if self._client is None:
                from google import genai

                self._client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

    def _score_uncached(self, text: str) -> tuple[int, float, str]:
        self._ensure_backend()
        if self.backend == "hf_local":
            import torch

            prompt = (
                "Classify the investor sentiment of the financial text as "
                "Positive, Neutral, or Negative.\n"
                f"Text: {text}\nSentiment:"
            )
            inputs = self._tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
            with torch.no_grad():
                logits = self._model(**inputs).logits[0, -1, self._class_token_ids]
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
            lbl = int(np.argmax(probs))
            score = float(probs[2] - probs[0])  # Calibrated P(positive) - P(negative)
            raw = json.dumps({"probs": [round(float(x), 4) for x in probs]})
            return lbl, score, raw

        if self.backend == "openai_compat":
            resp = self._client.chat.completions.create(
                model=self.model_name,
                temperature=0.0,
                max_tokens=50,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Text: {text}"},
                ],
            )
            raw = resp.choices[0].message.content or ""
            lbl, sc = _parse_llm_json(raw)
            return lbl, sc, raw

        if self.backend == "gemini":
            resp = self._client.models.generate_content(
                model=self.model_name,
                contents=f"{SYSTEM_PROMPT}\n\nText: {text}",
                config={"temperature": 0.0, "max_output_tokens": 50},
            )
            raw = resp.text or ""
            lbl, sc = _parse_llm_json(raw)
            return lbl, sc, raw

        return 1, 0.0, ""

    def _append_cache(self, key: str, label_id: int, score: float, raw: str) -> None:
        self._cache[key] = (label_id, score, raw)
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {"key": key, "label_id": label_id, "score": score, "raw": raw}
                    )
                    + "\n"
                )

    def predict(self, texts: Iterable[str]) -> tuple[np.ndarray, np.ndarray, float]:
        """Return (pred_labels, polarity_scores, elapsed_seconds_for_uncached_or_total)."""
        text_list = list(texts)
        preds = np.zeros(len(text_list), dtype=int)
        scores = np.zeros(len(text_list), dtype=float)

        t0 = time.perf_counter()
        for i, text in enumerate(text_list):
            key = _hash_key(self.backend, self.model_name, text)
            if key in self._cache:
                lbl, sc, _ = self._cache[key]
            else:
                lbl, sc, raw = self._score_uncached(text)
                self._append_cache(key, lbl, sc, raw)
            preds[i] = lbl
            scores[i] = sc
        elapsed = time.perf_counter() - t0
        return preds, scores, elapsed

