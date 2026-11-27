"""FinBERT financial sentiment inference wrapper (Step 4).

Uses `ProsusAI/finbert` and dynamically reads `model.config.id2label` to align
outputs to the canonical label order: 0=negative, 1=neutral, 2=positive.
"""

from __future__ import annotations

import time
from typing import Iterable

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


CANONICAL_LABELS = ("negative", "neutral", "positive")


class FinBERTSentiment:
    """Batched FinBERT scorer returning canonical probabilities & polarity."""

    def __init__(
        self,
        model_name: str = "ProsusAI/finbert",
        batch_size: int = 32,
        max_length: int = 128,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        # Map model output indices to canonical [negative=0, neutral=1, positive=2]
        raw_id2label = {int(k): v.lower().strip() for k, v in self.model.config.id2label.items()}
        self._col_map = [
            next(idx for idx, lbl in raw_id2label.items() if lbl.startswith(canon[:3]))
            for canon in CANONICAL_LABELS
        ]

    def predict_proba(self, texts: Iterable[str]) -> np.ndarray:
        """Return array of shape (N, 3) ordered [negative, neutral, positive]."""
        text_list = list(texts)
        if not text_list:
            return np.zeros((0, 3), dtype=float)

        all_probs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(text_list), self.batch_size):
                batch = text_list[start : start + self.batch_size]
                enc = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**enc).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                aligned = probs[:, self._col_map]
                all_probs.append(aligned)

        return np.vstack(all_probs)

    def predict(self, texts: Iterable[str]) -> tuple[np.ndarray, np.ndarray, float]:
        """Return (pred_labels, polarity_scores, elapsed_seconds)."""
        t0 = time.perf_counter()
        probs = self.predict_proba(texts)
        elapsed = time.perf_counter() - t0
        preds = np.argmax(probs, axis=1)
        scores = probs[:, 2] - probs[:, 0]  # P(positive) - P(negative)
        return preds, scores, elapsed

