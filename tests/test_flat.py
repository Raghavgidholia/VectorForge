
import numpy as np
import pytest

from vectorforge.store import VectorStore
from vectorforge.index.flat import FlatIndex
from vectorforge.metrics import euclidean, dotproduct, cosinefun


@pytest.fixture
def store():
    s = VectorStore(dim=3)

    s.add(
        [101, 102, 103, 104],
        [
            [1, 2, 3],
            [4, 5, 6],
            [1, 2, 4],
            [7, 8, 9]
        ]
    )

    return s


def test_euclidean_search(store):
    index = FlatIndex(store, "euclidean")
    result = index.search([1, 2, 3], 2)

    assert result[0][0] == 101
    assert result[0][1] == pytest.approx(0.0)
    assert len(result) == 2


def test_dot_search(store):
    index = FlatIndex(store, "dot")
    result = index.search([1, 2, 3], 2)

    assert result[0][0] == 104
    assert len(result) == 2
    assert result[0][1] >= result[1][1]


def test_cosine_search(store):
    index = FlatIndex(store, "cosine")
    result = index.search([1, 2, 3], 2)

    assert result[0][0] == 101
    assert result[0][1] == pytest.approx(1.0, abs=1e-5)
    assert result[0][1] >= result[1][1]


def test_zero_k(store):
    index = FlatIndex(store, "euclidean")
    assert index.search([1, 2, 3], 0) == []


def test_k_greater_than_store(store):
    index = FlatIndex(store, "euclidean")
    result = index.search([1, 2, 3], 10)

    assert len(result) == 4


def test_k_equal_store_size(store):
    index = FlatIndex(store, "euclidean")
    result = index.search([1, 2, 3], 4)

    assert len(result) == 4


def test_empty_store():
    s = VectorStore(dim=3)
    index = FlatIndex(s, "euclidean")

    assert index.search([1, 2, 3], 5) == []


def test_invalid_metric(store):
    with pytest.raises(ValueError):
        FlatIndex(store, "invalid")


def test_invalid_query_dimension(store):
    index = FlatIndex(store, "euclidean")

    with pytest.raises(ValueError):
        index.search([1, 2], 2)


def test_invalid_query_on_empty_store():
    s = VectorStore(dim=3)
    index = FlatIndex(s, "euclidean")

    with pytest.raises(ValueError):
        index.search([1, 2], 5)


def test_cosine_zero_vectors():
    s = VectorStore(dim=3)
    s.add(
        [101, 102],
        [
            [0, 0, 0],
            [1, 0, 0]
        ]
    )

    index = FlatIndex(s, "cosine")

    # Zero query: all cosine scores should be zero.
    result = index.search([0, 0, 0], 2)

    assert [r[0] for r in result] == [101, 102]
    assert all(r[1] == 0.0 for r in result)

    # Nonzero query: zero stored vector gets cosine score zero.
    result = index.search([1, 0, 0], 2)

    assert result[0][0] == 102
    assert result[1][0] == 101
    assert result[1][1] == 0.0


@pytest.mark.parametrize(
    "metric, pairwise, reverse",
    [
        ("euclidean", euclidean, False),
        ("dot", dotproduct, True),
        ("cosine", cosinefun, True)
    ]
)
def test_matches_slow_reference(metric, pairwise, reverse):
    rng = np.random.default_rng(42)

    vectors = rng.normal(size=(50, 5)).astype(np.float32)
    query = rng.normal(size=5).astype(np.float32)
    ids = list(range(100, 150))

    s = VectorStore(dim=5)
    s.add(ids, vectors)

    index = FlatIndex(s, metric)
    result = index.search(query, 10)

    # Slow reference implementation using pairwise functions.
    reference = [
        (vid, float(pairwise(vector, query)), i)
        for i, (vid, vector) in enumerate(zip(ids, vectors))
    ]

    if reverse:
        reference.sort(key=lambda x: (-x[1], x[2]))
    else:
        reference.sort(key=lambda x: (x[1], x[2]))

    expected = reference[:10]

    assert [r[0] for r in result] == [r[0] for r in expected]

    for actual, wanted in zip(result, expected):
        assert actual[1] == pytest.approx(wanted[1], abs=1e-5)


def test_tie_breaking():
    s = VectorStore(dim=2)
    s.add(
        [101, 102, 103],
        [
            [1, 0],
            [1, 0],
            [1, 0]
        ]
    )

    index = FlatIndex(s, "dot")
    result = index.search([1, 0], 2)

    assert [r[0] for r in result] == [101, 102]
