"""Central configuration and reproducibility settings for Project 5."""

from dataclasses import dataclass, field
from pathlib import Path
import random
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"


def set_global_seed(seed: int = 42) -> None:
    """Fix random seeds across Python and NumPy (and PyTorch if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


@dataclass(frozen=True)
class ProjectConfig:
    seed: int = 42

    # Sentiment label mapping (canonical 3-class schema)
    label2id: dict[str, int] = field(
        default_factory=lambda: {"negative": 0, "neutral": 1, "positive": 2}
    )
    id2label: dict[int, str] = field(
        default_factory=lambda: {0: "negative", 1: "neutral", 2: "positive"}
    )

    # Liquid equity universe (large-cap US equities for news-signal alignment)
    tickers: tuple[str, ...] = (
        "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA",
        "JPM", "BAC", "GS", "MS", "V", "MA",
        "JNJ", "PFE", "UNH", "XOM", "CVX",
        "WMT", "COST", "DIS", "NFLX", "INTC", "AMD",
    )

    # Purged walk-forward cross-validation (Challenge C4)
    n_splits: int = 5
    purge_days: int = 5       # Drop training observations within 5 trading days of test start
    embargo_days: int = 5     # Buffer after test window before subsequent training observations

    # Long/short portfolio & transaction cost parameters
    holding_days: int = 1
    quantile_pct: float = 0.20          # Top 20% long, bottom 20% short
    transaction_cost_bps: float = 10.0  # 10 bps per side (0.10%) default realistic institutional cost
    cost_grid_bps: tuple[float, ...] = (0.0, 5.0, 10.0, 20.0)

    # Models
    finbert_model_name: str = "ProsusAI/finbert"
    zeroshot_hf_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"

