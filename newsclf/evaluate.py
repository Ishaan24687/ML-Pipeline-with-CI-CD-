import sys

import joblib
from sklearn.metrics import classification_report, f1_score

from newsclf import config, data


def main():
    Xte, yte, names = data.load("test")
    pipe = joblib.load(config.MODEL_PATH)
    preds = pipe.predict(Xte)
    f1 = f1_score(yte, preds, average="macro")
    print(classification_report(yte, preds, target_names=names))
    print(f"macro_f1={f1:.3f}  gate={config.F1_GATE}")
    if f1 < config.F1_GATE:
        print("GATE FAILED")  # non-zero exit = CI fails
        sys.exit(1)
    print("GATE PASSED")


if __name__ == "__main__":
    main()
