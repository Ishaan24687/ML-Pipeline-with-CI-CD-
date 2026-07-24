# newsclf — News Classifier with CI/CD & MLflow

[![CI](https://github.com/Ishaan24687/ML-Pipeline-with-CI-CD-/actions/workflows/ci.yml/badge.svg)](https://github.com/Ishaan24687/ML-Pipeline-with-CI-CD-/actions/workflows/ci.yml)

A small, end-to-end ML pipeline that classifies news text into one of four
[20 Newsgroups](https://scikit-learn.org/stable/datasets/real_world.html#newsgroups-dataset)
categories. It ties together a scikit-learn model, MLflow experiment tracking,
a FastAPI service with a browser UI, and a GitHub Actions pipeline whose
**quality gate blocks a merge if the model underperforms**.

- **Model:** TF-IDF `(1,2)`-grams → `LogisticRegression`
- **Categories:** `comp.graphics`, `rec.sport.hockey`, `sci.space`, `talk.politics.mideast`
- **Quality gate:** macro-F1 must be ≥ `0.75` (currently ~`0.88`)

---

## Architecture

```mermaid
flowchart LR
    subgraph src["Source · newsclf/"]
        CFG["config.py<br/>categories · F1 gate · paths"]
        DATA["data.py<br/>load 20 Newsgroups"]
    end

    DATA -->|"train / test split"| TRAIN
    CFG -.->|config| DATA
    CFG -.->|config| TRAIN
    CFG -.->|config| EVAL
    CFG -.->|config| SERVE

    subgraph pipe["Model pipeline · newsclf.train"]
        TRAIN["TF-IDF Vectorizer<br/>→ LogisticRegression"]
    end

    TRAIN -->|"joblib.dump"| MODEL[("models/model.joblib")]
    TRAIN -->|"params + macro_f1"| MLF[("mlflow.db<br/>SQLite tracking")]
    MLF --> UI["MLflow UI<br/>http://127.0.0.1:5000"]

    MODEL --> EVAL["evaluate.py<br/>macro_f1 ≥ 0.75 gate"]
    MODEL --> SERVE["serve.py · FastAPI<br/>GET / · /health · POST /predict"]
    SERVE --> USER(["Browser UI<br/>http://127.0.0.1:8000"])
```

### Components

| File | Responsibility |
|------|----------------|
| `newsclf/config.py` | Single source of truth: `CATEGORIES`, `F1_GATE`, `MODEL_PATH`, MLflow `EXPERIMENT`. |
| `newsclf/data.py` | Loads the 20 Newsgroups `train`/`test` splits (downloads & caches on first use). |
| `newsclf/train.py` | Fits the TF-IDF + LogisticRegression pipeline, logs params & `macro_f1` to MLflow, saves `models/model.joblib`. |
| `newsclf/evaluate.py` | Scores the saved model on the test split and **exits non-zero if `macro_f1 < F1_GATE`** — the merge gate. |
| `newsclf/serve.py` | FastAPI app: browser UI at `/`, `GET /health`, `POST /predict` (returns the label + ranked confidences). |
| `tests/` | `test_data.py` (offline data-shape check) and `test_model.py` (prediction smoke test, runs after training). |

---

## CI/CD pipeline

`.github/workflows/ci.yml` runs on every push and pull request. Each step must
pass before the next runs, so a bad model can never be merged.

```mermaid
flowchart LR
    PUSH(["push / pull_request"]) --> SYNC["uv sync"]
    SYNC --> RUFF["ruff check ."]
    RUFF --> TD["pytest tests/test_data.py"]
    TD --> TR["python -m newsclf.train<br/>(build model)"]
    TR --> TM["pytest tests/test_model.py"]
    TM --> GATE{"evaluate<br/>macro_f1 ≥ 0.75?"}
    GATE -->|yes| PASS["✅ pipeline green"]
    GATE -->|no| FAIL["❌ merge blocked"]
```

The model artifact is a **CI build product** — it is trained fresh in the
pipeline (never committed), then tested and gated.

---

## Getting started

Requires [uv](https://docs.astral.sh/uv/) and Python ≥ 3.12.

```bash
# 1. install dependencies (incl. dev tools)
uv sync

# 2. train — logs to MLflow and writes models/model.joblib
uv run python -m newsclf.train

# 3. evaluate + quality gate (exit code 0 = passed)
uv run python -m newsclf.evaluate

# 4. serve the API + browser UI  →  http://127.0.0.1:8000
uv run python -m uvicorn newsclf.serve:app --port 8000

# 5. view experiment tracking    →  http://127.0.0.1:5000
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Example request:

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"NASA launches a rocket into orbit around the moon"}'
# {"category":"sci.space","scores":[{"category":"sci.space","confidence":0.916}, ...]}
```

> **MLflow note:** always pass `--backend-store-uri sqlite:///mlflow.db`. MLflow 3.x
> puts the `./mlruns` file store in *maintenance mode* and the UI refuses to serve
> it; runs are logged to SQLite (`train.py` sets this automatically unless
> `MLFLOW_TRACKING_URI` is already set).

---

## Project structure

```
.
├── .github/workflows/ci.yml   # lint → data test → train → model test → gate
├── newsclf/
│   ├── config.py              # categories, F1 gate, paths, experiment name
│   ├── data.py                # 20 Newsgroups loader
│   ├── train.py               # TF-IDF + LogisticRegression + MLflow logging
│   ├── evaluate.py            # scores model; non-zero exit below the F1 gate
│   └── serve.py               # FastAPI: /, /health, /predict
├── tests/
│   ├── test_data.py
│   └── test_model.py
├── pyproject.toml
└── README.md
```

Model artifacts (`models/`), MLflow data (`mlflow.db`, `mlruns/`), and the
virtualenv (`.venv`) are git-ignored.
