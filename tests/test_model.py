# Runs after `python -m newsclf.train`, so the model file exists.
import joblib

from newsclf import config


def test_predicts_valid_class():
    pipe = joblib.load(config.MODEL_PATH)
    assert pipe.predict(["NASA launches a rocket into orbit"])[0] in range(4)
