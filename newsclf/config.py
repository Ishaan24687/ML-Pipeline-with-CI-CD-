"""Central configuration for the news classifier.

All tunable knobs (dataset selection, TF-IDF/model hyperparameters, artifact
paths, and MLflow settings) live here so the training, evaluation, and serving
code share a single source of truth.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

# Repository root (two levels up from this file: newsclf/config.py -> repo/).
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseModel):
    """Runtime configuration, validated by pydantic."""

    # --- Dataset (sklearn 20 Newsgroups) ---
    # None selects all 20 categories. Set a list to train on a subset.
    categories: list[str] | None = None
    # Strip metadata that lets models "cheat" instead of learning the text.
    remove: tuple[str, ...] = ("headers", "footers", "quotes")
    random_state: int = 42

    # --- TF-IDF vectorizer ---
    max_features: int | None = 50_000
    ngram_range: tuple[int, int] = (1, 2)
    min_df: int = 2
    sublinear_tf: bool = True

    # --- LogisticRegression classifier ---
    C: float = 10.0
    max_iter: int = 1000

    # --- Artifact paths ---
    model_dir: Path = PROJECT_ROOT / "models"
    model_filename: str = "newsclf.joblib"

    # --- MLflow ---
    # Empty string -> MLflow's default local ./mlruns store.
    mlflow_tracking_uri: str = ""
    experiment_name: str = "newsclf"

    @property
    def model_path(self) -> Path:
        """Full path to the persisted model artifact."""
        return self.model_dir / self.model_filename


# Module-level singleton imported across the package.
settings = Settings()
