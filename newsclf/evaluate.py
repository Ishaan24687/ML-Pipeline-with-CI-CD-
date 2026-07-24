"""Evaluate a persisted news classifier on the test split.

Run with:
    python -m newsclf.evaluate
"""

from __future__ import annotations

import joblib
from sklearn.metrics import accuracy_score, classification_report, f1_score

from . import data
from .config import settings


def load_model() -> dict:
    """Load the persisted model artifact ({"pipeline", "target_names"})."""
    if not settings.model_path.exists():
        raise FileNotFoundError(
            f"No model at {settings.model_path}. "
            "Train one first with `python -m newsclf.train`."
        )
    return joblib.load(settings.model_path)


def evaluate() -> dict[str, float]:
    """Score the persisted model on the held-out test split."""
    artifact = load_model()
    pipeline = artifact["pipeline"]
    target_names = artifact["target_names"]

    test_ds = data.load_test()
    preds = pipeline.predict(test_ds.texts)

    accuracy = accuracy_score(test_ds.labels, preds)
    f1_macro = f1_score(test_ds.labels, preds, average="macro")

    print(f"[evaluate] accuracy={accuracy:.4f}  f1_macro={f1_macro:.4f}")
    print(classification_report(test_ds.labels, preds, target_names=target_names))

    return {"accuracy": accuracy, "f1_macro": f1_macro}


def main() -> None:
    evaluate()


if __name__ == "__main__":
    main()
