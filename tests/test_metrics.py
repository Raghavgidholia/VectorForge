import numpy as np
import pytest
from vectorforge.metrics import euclidean, dotproduct, cosinefun

q = np.array([1, 0])

def test_euclidean_value():
    assert euclidean(q, np.array([3, 4])) == pytest.approx(np.sqrt(20))

def test_euclidean_shape_mismatch():
    with pytest.raises(ValueError):
        euclidean(q, np.array([1]))

def test_dotproduct_value():
    assert dotproduct(q, np.array([3, 4])) == pytest.approx(3.0)

def test_dotproduct_shape_mismatch():
    with pytest.raises(ValueError):
        dotproduct(q, np.array([1]))

def test_cosine_value():
    assert cosinefun(q, np.array([3, 4])) == pytest.approx(0.6)

def test_cosine_shape_mismatch():
    with pytest.raises(ValueError):
        cosinefun(q, np.array([1]))