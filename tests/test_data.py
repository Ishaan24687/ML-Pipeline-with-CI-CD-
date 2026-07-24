from newsclf import data


def test_shapes():
    X, y, names = data.load("train")
    assert len(X) == len(y) > 0
    assert len(names) == 4
