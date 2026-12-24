
import numpy as np
import pytest

from vectorforge.store import VectorStore


def test_add_and_get():
    store = VectorStore(3)

    store.add(
        [101, 102],
        np.array([[1, 2, 3], [4, 5, 6]])
    )

    assert len(store) == 2
    np.testing.assert_array_equal(
        store.get(101),
        np.array([1, 2, 3], dtype=np.float32)
    )


def test_wrong_dimension():
    store = VectorStore(3)

    with pytest.raises(ValueError):
        store.add([101], np.array([[1, 2]]))


def test_duplicate_id():
    store = VectorStore(3)
    store.add([101], np.array([[1, 2, 3]]))

    with pytest.raises(ValueError):
        store.add([101], np.array([[4, 5, 6]]))

    assert len(store) == 1


def test_batch_duplicate():
    store = VectorStore(3)

    with pytest.raises(ValueError):
        store.add(
            [101, 101],
            np.array([[1, 2, 3], [4, 5, 6]])
        )

    assert len(store) == 0




def test_list_input():
    store = VectorStore(3)
    store.add([101], [[1, 2, 3]])

    np.testing.assert_array_equal(
        store.get(101),
        np.array([1, 2, 3], dtype=np.float32)
    )


def test_get_missing_id():
    store = VectorStore(3)

    with pytest.raises(KeyError):
        store.get(999)


def test_get_returns_copy():
    store = VectorStore(3)
    store.add([101], [[1, 2, 3]])

    result = store.get(101)
    result[0] = 99

    assert store.get(101)[0] == 1


def test_bulk_add():
    store = VectorStore(3)

    ids = list(range(1000))
    vectors = np.random.rand(1000, 3).astype(np.float32)

    store.add(ids, vectors)

    assert len(store) == 1000
    assert 999 in store

