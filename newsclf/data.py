from sklearn.datasets import fetch_20newsgroups

from newsclf import config


def load(split):          # split = "train" or "test"
    d = fetch_20newsgroups(subset=split, categories=config.CATEGORIES,
                           remove=("headers", "footers", "quotes"))
    return d.data, d.target, d.target_names
