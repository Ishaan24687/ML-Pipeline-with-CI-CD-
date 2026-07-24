"""Tests for newsclf.data.

These run fully offline: fetch_20newsgroups is monkeypatched so no network
access or dataset download is required.
"""

from __future__ import annotations

import pytest

from newsclf import data
from newsclf.config import settings


class _FakeBunch:
    """Stand-in for the sklearn Bunch returned by fetch_20newsgroups."""

    def __init__(self) -> None:
        self.data = ["god religion belief", "car engine horsepower", "gpu driver"]
        self.target = [0, 1, 2]
        self.target_names = ["alt.atheism", "rec.autos", "comp.graphics"]


@pytest.fixture
def fake_fetch(monkeypatch):
    """Patch data.fetch_20newsgroups and capture the kwargs it was called with."""
    captured: dict = {}

    def _fake(**kwargs):
        captured.update(kwargs)
        return _FakeBunch()

    monkeypatch.setattr(data, "fetch_20newsgroups", _fake)
    return captured


def test_load_split_returns_dataset(fake_fetch):
    ds = data.load_split("train")
    assert isinstance(ds, data.Dataset)
    assert len(ds) == 3
    assert len(ds.texts) == len(ds.labels) == 3
    assert ds.target_names == ["alt.atheism", "rec.autos", "comp.graphics"]


def test_labels_are_ints(fake_fetch):
    ds = data.load_split("train")
    assert all(isinstance(label, int) for label in ds.labels)


def test_load_split_forwards_config(fake_fetch):
    data.load_split("test")
    assert fake_fetch["subset"] == "test"
    assert fake_fetch["remove"] == settings.remove
    assert fake_fetch["categories"] == settings.categories
    assert fake_fetch["random_state"] == settings.random_state


def test_load_train_and_test_helpers(fake_fetch):
    assert isinstance(data.load_train(), data.Dataset)
    assert isinstance(data.load_test(), data.Dataset)
    # load_test must request the "test" subset (last call wins in captured dict).
    assert fake_fetch["subset"] == "test"
