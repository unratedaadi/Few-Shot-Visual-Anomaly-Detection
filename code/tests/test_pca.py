import numpy as np
import pytest
from subspacead.pca import Subspace
from subspacead.metrics import safe_auc
from subspacead.nearest import NearestPatch


def test_residual():
    model = Subspace(1).fit([[0, 0], [1, 0], [2, 0]])
    assert model.score([[1, 0]])[0] < 1e-8
    assert model.score([[1, 2]])[0] == pytest.approx(2)


def test_invalid():
    with pytest.raises(ValueError):
        Subspace().fit([[1, 2]])


def test_auc():
    assert safe_auc([0, 1], [0, 1]) == 1
    assert safe_auc([0, 0], [0, 1]) is None


def test_nearest():
    model = NearestPatch().fit([[0, 0], [2, 0]])
    assert model.score([[1, 0]])[0] == pytest.approx(1)
