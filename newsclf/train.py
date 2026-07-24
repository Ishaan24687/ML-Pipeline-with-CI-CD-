import os

import joblib
import mlflow
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from newsclf import config, data


def main():
    Xtr, ytr, _ = data.load("train")
    Xte, yte, _ = data.load("test")
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    # MLflow's file store (./mlruns) is in maintenance mode in 3.x and raises on
    # use; default to a SQLite backend unless the caller set the URI explicitly.
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(config.EXPERIMENT)
    with mlflow.start_run():
        pipe.fit(Xtr, ytr)
        f1 = f1_score(yte, pipe.predict(Xte), average="macro")
        mlflow.log_param("model", "tfidf+logreg")
        mlflow.log_metric("macro_f1", f1)
        joblib.dump(pipe, config.MODEL_PATH)
        mlflow.log_artifact(str(config.MODEL_PATH))
        print(f"macro_f1={f1:.3f} -> saved {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
