"""Dataset loading for the news classifier.

Wraps scikit-learn's built-in 20 Newsgroups dataset. It downloads and caches
automatically on first use (into scikit-learn's home dir), so no local data
files are required.
"""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.datasets import fetch_20newsgroups

from .config import settings


@dataclass
class Dataset:
    """A single split of news documents and their integer labels."""

    texts: list[str]
    labels: list[int]
    target_names: list[str]

    def __len__(self) -> int:
        return len(self.texts)


def load_split(subset: str) -> Dataset:
    """Load a named split ("train" or "test") of 20 Newsgroups."""
    bunch = fetch_20newsgroups(
        subset=subset,
        categories=settings.categories,
        remove=settings.remove,
        random_state=settings.random_state,
        shuffle=True,
    )
    return Dataset(
        texts=list(bunch.data),
        labels=[int(label) for label in bunch.target],
        target_names=list(bunch.target_names),
    )


def load_train() -> Dataset:
    """Load the training split."""
    return load_split("train")


def load_test() -> Dataset:
    """Load the held-out test split."""
    return load_split("test")
