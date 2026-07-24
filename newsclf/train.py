"""Train the news classifier.

Builds a TF-IDF + LogisticRegression pipeline, fits it on the 20 Newsgroups
training split, evaluates on the test split, logs params/metrics to MLflow, and
persists the fitted pipeline (plus label names) with joblib.

Run with:
    python -m newsclf.train
"""

from __future__ import annotations

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

from . import data
from .config import settings


def build_pipeline() -> Pipeline:
    """Construct the (unfitted) TF-IDF + LogisticRegression pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=settings.max_features,
                    ngram_range=settings.ngram_range,
                    min_df=settings.min_df,
                    sublinear_tf=settings.sublinear_tf,
                    stop_words="english",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=settings.C,
                    max_iter=settings.max_iter,
                    random_state=settings.random_state,
                ),
            ),
        ]
    )


def _log_mlflow_model(pipeline: Pipeline) -> None:
    """Best-effort MLflow model logging (never blocks a successful train)."""
    try:
        import mlflow.sklearn

        mlflow.sklearn.log_model(pipeline, name="model")
    except Exception as exc:  # pragma: no cover - logging is non-critical
        print(f"[train] Skipped MLflow model logging: {exc}")


def save_model(pipeline: Pipeline, target_names: list[str]) -> None:
    """Persist the fitted pipeline and its label names to disk."""
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    artifact = {"pipeline": pipeline, "target_names": target_names}
    joblib.dump(artifact, settings.model_path)
    print(f"[train] Saved model -> {settings.model_path}")


def train() -> Pipeline:
    """Run the full training + evaluation + persistence flow."""
    import mlflow

    print("[train] Loading 20 Newsgroups (downloads on first run)...")
    train_ds = data.load_train()
    test_ds = data.load_test()
    print(f"[train] train={len(train_ds)} docs, test={len(test_ds)} docs, "
          f"{len(train_ds.target_names)} classes")

    pipeline = build_pipeline()

    if settings.mlflow_tracking_uri:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.experiment_name)

    with mlflow.start_run():
        mlflow.log_params(
            {
                "max_features": settings.max_features,
                "ngram_range": settings.ngram_range,
                "min_df": settings.min_df,
                "sublinear_tf": settings.sublinear_tf,
                "C": settings.C,
                "max_iter": settings.max_iter,
                "n_classes": len(train_ds.target_names),
            }
        )

        print("[train] Fitting pipeline...")
        pipeline.fit(train_ds.texts, train_ds.labels)

        preds = pipeline.predict(test_ds.texts)
        accuracy = accuracy_score(test_ds.labels, preds)
        f1_macro = f1_score(test_ds.labels, preds, average="macro")
        mlflow.log_metrics({"accuracy": accuracy, "f1_macro": f1_macro})

        print(f"[train] accuracy={accuracy:.4f}  f1_macro={f1_macro:.4f}")
        print(
            classification_report(
                test_ds.labels, preds, target_names=test_ds.target_names
            )
        )

        save_model(pipeline, train_ds.target_names)
        _log_mlflow_model(pipeline)

    return pipeline


def main() -> None:
    train()


if __name__ == "__main__":
    main()
