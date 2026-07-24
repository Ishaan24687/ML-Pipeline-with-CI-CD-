from pathlib import Path

CATEGORIES = [
    "sci.space",
    "rec.sport.hockey",
    "talk.politics.mideast",
    "comp.graphics",
]

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "model.joblib"

F1_GATE = 0.75  # the bar a model must clear to ship
EXPERIMENT = "newsclf"
