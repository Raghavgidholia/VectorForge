
import numpy as np
import pytest

from vectorforge.store import VectorStore
from vectorforge.index.ivf import IVFIndex
from vectorforge.index.flat import FlatIndex


@pytest.fixture
def sample_store():
    store = VectorStore(dim=2)

    X = np.array([
        [1, 2], [2, 3], [3, 2],
        [8, 9], [9, 8], [8, 8],
        [20, 1], [21, 2], [19, 2],
        [15, 15], [16, 14], [14, 16]
    ], dtype=np.float32)

    store.add([f"id{i}" for i in range(len(X))], X)
    return store


def test_ivf_partition(sample_store):
    ivf = IVFIndex(sample_store, "euclidean", nlist=3)
    ivf.build()

    all_indices = np.concatenate(ivf.inverted_lists)

    np.testing.assert_array_equal(
        np.sort(all_indices),
        np.arange(len(sample_store))
    )


@pytest.mark.parametrize("metric", ["euclidean", "dot", "cosine"])
def test_full_probe_matches_flat_ids(sample_store, metric):
    ivf = IVFIndex(sample_store, metric, nlist=3, seed=42)
    ivf.build()

    flat = FlatIndex(sample_store, metric)

    queries = [
        np.array([1, 2], dtype=np.float32),
        np.array([8, 9], dtype=np.float32),
        np.array([20, 1], dtype=np.float32),
        np.array([10, 10], dtype=np.float32)
    ]

    for query in queries:
        actual = ivf.search(query, k=5, nprobe=3)
        expected = flat.search(query, k=5)

        assert [x[0] for x in actual] == [x[0] for x in expected]


@pytest.mark.parametrize("metric", ["euclidean", "dot", "cosine"])
def test_full_probe_scores_match_flat(sample_store, metric):
    ivf = IVFIndex(sample_store, metric, nlist=3, seed=42)
    ivf.build()

    flat = FlatIndex(sample_store, metric)
    query = np.array([3, 4], dtype=np.float32)

    actual = ivf.search(query, k=5, nprobe=3)
    expected = flat.search(query, k=5)

    assert [x[0] for x in actual] == [x[0] for x in expected]

    assert [x[1] for x in actual] == pytest.approx(
        [x[1] for x in expected],
        rel=1e-5,
        abs=1e-5
    )


def test_ivf_partial_search(sample_store):
    ivf = IVFIndex(sample_store, "euclidean", nlist=3, seed=42)
    ivf.build()

    query = np.array([1, 2], dtype=np.float32)
    result = ivf.search(query, k=3, nprobe=1)

    assert len(result) == 3
    assert len({x[0] for x in result}) == 3


def test_ivf_nprobe_clamped(sample_store):
    ivf = IVFIndex(sample_store, "euclidean", nlist=3)
    ivf.build()

    query = np.array([1, 2], dtype=np.float32)

    actual = ivf.search(query, k=5, nprobe=100)
    expected = FlatIndex(sample_store, "euclidean").search(query, 5)

    assert [x[0] for x in actual] == [x[0] for x in expected]


def test_ivf_fewer_than_k_candidates(sample_store):
    ivf = IVFIndex(sample_store, "euclidean", nlist=3, seed=42)
    ivf.build()

    query = np.array([1, 2], dtype=np.float32)
    result = ivf.search(query, k=100, nprobe=1)

    assert len(result) == len(sample_store)
    assert len({x[0] for x in result}) == len(sample_store)


def test_ivf_results_best_first(sample_store):
    for metric in ("euclidean", "dot", "cosine"):
        ivf = IVFIndex(sample_store, metric, nlist=3, seed=42)
        ivf.build()

        query = np.array([3, 4], dtype=np.float32)
        result = ivf.search(query, k=5, nprobe=3)
        scores = [x[1] for x in result]

        if metric == "euclidean":
            assert scores == sorted(scores)
        else:
            assert scores == sorted(scores, reverse=True)


def test_ivf_search_before_build(sample_store):
    ivf = IVFIndex(sample_store, "euclidean", nlist=3)

    with pytest.raises(RuntimeError):
        ivf.search(np.array([1, 2]), k=3)


def test_ivf_invalid_metric(sample_store):
    with pytest.raises(ValueError):
        IVFIndex(sample_store, "manhattan", nlist=3)


@pytest.mark.parametrize("nlist", [0, -1])
def test_ivf_invalid_nlist(sample_store, nlist):
    with pytest.raises(ValueError):
        IVFIndex(sample_store, "euclidean", nlist=nlist)


def test_ivf_nlist_greater_than_vectors(sample_store):
    ivf = IVFIndex(sample_store, "euclidean", nlist=100)

    with pytest.raises(ValueError):
        ivf.build()


def test_ivf_empty_store():
    store = VectorStore(dim=2)
    ivf = IVFIndex(store, "euclidean", nlist=1)

    with pytest.raises(ValueError):
        ivf.build()


def test_ivf_wrong_query_dimension(sample_store):
    ivf = IVFIndex(sample_store, "euclidean", nlist=3)
    ivf.build()

    with pytest.raises(ValueError):
        ivf.search(np.array([1, 2, 3]), k=3)


@pytest.mark.parametrize("k", [0, -1, 1.5])
def test_ivf_invalid_k(sample_store, k):
    ivf = IVFIndex(sample_store, "euclidean", nlist=3)
    ivf.build()

    with pytest.raises(ValueError):
        ivf.search(np.array([1, 2]), k=k)


@pytest.mark.parametrize("nprobe", [0, -1, 1.5])
def test_ivf_invalid_nprobe(sample_store, nprobe):
    ivf = IVFIndex(sample_store, "euclidean", nlist=3)
    ivf.build()

    with pytest.raises(ValueError):
        ivf.search(np.array([1, 2]), k=3, nprobe=nprobe)


def test_ivf_stale_index(sample_store):
    ivf = IVFIndex(sample_store, "euclidean", nlist=3)
    ivf.build()

    sample_store.add(["new_id"], np.array([[100, 100]], dtype=np.float32))

    with pytest.raises(RuntimeError, match="changed after IVF build"):
        ivf.search(np.array([1, 2]), k=3)


def test_ivf_deterministic_build(sample_store):
    ivf1 = IVFIndex(sample_store, "euclidean", nlist=3, seed=42)
    ivf2 = IVFIndex(sample_store, "euclidean", nlist=3, seed=42)

    ivf1.build()
    ivf2.build()

    np.testing.assert_allclose(ivf1.centroids, ivf2.centroids)

    for a, b in zip(ivf1.inverted_lists, ivf2.inverted_lists):
        np.testing.assert_array_equal(a, b)


def test_ivf_recall_increases_with_nprobe():
    from bench.metrics import recall_at_k

    rng = np.random.default_rng(42)
    centers = np.array([
        [0, 0], [100, 0], [0, 100], [100, 100],
        [200, 0], [0, 200], [200, 200], [100, 200]
    ], dtype=np.float32)

    clusters = [
        center + rng.normal(0, 3, size=(100, 2))
        for center in centers
    ]
    X = np.vstack(clusters).astype(np.float32)

    store = VectorStore(dim=2)
    store.add([f"id{i}" for i in range(len(X))], X)

    ivf = IVFIndex(store, "euclidean", nlist=8, seed=42)
    ivf.build()

    flat = FlatIndex(store, "euclidean")

    queries = np.vstack([
        center + rng.normal(0, 3, size=(10, 2))
        for center in centers
    ]).astype(np.float32)

    recalls = []

    for nprobe in (1, 2, 4, 8):
        values = []

        for query in queries:
            exact = [x[0] for x in flat.search(query, k=10)]
            approx = [
                x[0] for x in ivf.search(query, k=10, nprobe=nprobe)
            ]
            values.append(recall_at_k(exact, approx, 10))

        recalls.append(float(np.mean(values)))

    assert recalls == sorted(recalls)
    assert recalls[-1] > 0.9
