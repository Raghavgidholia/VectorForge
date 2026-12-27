import numpy as np
import pytest
 
from vectorforge.kmeans import kmeans, _squared_distances, _assign
 
 
def make_blobs(seed=0, per=50):
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0], [20, 0], [0, 20]], dtype=np.float32)
    X = np.vstack([c + rng.normal(0, 0.5, size=(per, 2)) for c in centers])
    labels = np.repeat(np.arange(3), per)
    return X.astype(np.float32), labels, centers
 
 
def test_recovers_three_blobs():
    X, labels, centers = make_blobs()
    cents, assign = kmeans(X, 3, seed=1)
    # each true blob must map to exactly one cluster, and all clusters differ
    mapped = [np.bincount(assign[labels == b]).argmax() for b in range(3)]
    assert len(set(mapped)) == 3
    for b in range(3):
        assert np.all(assign[labels == b] == mapped[b])
    # centroids are near the true centres
    for b in range(3):
        assert np.linalg.norm(cents[mapped[b]] - centers[b]) < 1.0
 
 
def test_same_seed_same_result():
    X, _, _ = make_blobs()
    c1, a1 = kmeans(X, 3, seed=7)
    c2, a2 = kmeans(X, 3, seed=7)
    np.testing.assert_array_equal(c1, c2)
    np.testing.assert_array_equal(a1, a2)
 
 
def test_invalid_k():
    X, _, _ = make_blobs(per=2)
    with pytest.raises(ValueError):
        kmeans(X, len(X) + 1)
    with pytest.raises(ValueError):
        kmeans(X, 0)
 
 
def test_invalid_inputs():
    with pytest.raises(ValueError):
        kmeans(np.zeros(5), 2)
    with pytest.raises(ValueError):
        kmeans(np.array([[1.0, np.nan], [2.0, 3.0]]), 1)
    with pytest.raises(ValueError):
        kmeans(np.zeros((4, 2)), 2, max_iter=0)
 
 
def test_inertia_never_increases():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(500, 8)).astype(np.float32)
    _, _, hist = kmeans(X, 10, seed=2, max_iter=30, return_history=True)
    assert len(hist) >= 2
    for prev, cur in zip(hist, hist[1:]):
        assert cur <= prev * (1 + 1e-5)  # allow only float rounding noise
 
 
def test_squared_distances_matches_slow_version():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 5)).astype(np.float32)
    C = rng.normal(size=(4, 5)).astype(np.float32)
    slow = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2)
    np.testing.assert_allclose(_squared_distances(X, C), slow, atol=1e-4)
 
 
def test_assign_chunking_matches_unchunked():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(1000, 6)).astype(np.float32)
    C = rng.normal(size=(7, 6)).astype(np.float32)
    np.testing.assert_array_equal(_assign(X, C, chunk_size=64), _assign(X, C))
 
 
def test_empty_cluster_is_reseeded():
    # duplicate points can start two centroids in the same place
    X = np.array([[0, 0]] * 5 + [[10, 10]] * 5, dtype=np.float32)
    cents, assign = kmeans(X, 3, seed=0, sample_size=None)
    assert cents.shape == (3, 2)
    assert np.isfinite(cents).all()
 
 
def test_sampling_still_assigns_all_points():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(2000, 4)).astype(np.float32)
    cents, assign = kmeans(X, 5, sample_size=300, seed=0)
    assert assign.shape == (2000,)
    assert assign.min() >= 0 and assign.max() < 5
 