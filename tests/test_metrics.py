import numpy as np
import pytest
from vectorforge.metrics import euclidean

q = np.array([1, 0])

def test_euclidean_value():
    assert euclidean(q, np.array([3, 4])) == pytest.approx(np.sqrt(20))

def test_euclidean_shape_mismatch():
    with pytest.raises(ValueError):
        euclidean(q, np.array([1]))