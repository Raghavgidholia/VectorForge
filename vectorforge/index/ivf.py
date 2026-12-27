
import numpy as np

from vectorforge.kmeans import kmeans, _squared_distances
from vectorforge.index._ranking import select_top_k


def _unit(A):
    n = np.linalg.norm(A, axis=-1, keepdims=True)
    return A / np.where(n == 0, 1.0, n)


class IVFIndex:
    def __init__(self, store, metric, nlist, seed=0, sample_size=50000):
        if metric not in ("cosine", "euclidean", "dot"):
            raise ValueError("Metric not recognized")
        if not isinstance(nlist, (int, np.integer)) or nlist <= 0:
            raise ValueError("nlist must be a positive integer")

        self.store = store
        self.metric = metric
        self.nlist = nlist
        self.seed = seed
        self.sample_size = sample_size

        self.centroids = None
        self.inverted_lists = None
        self._built_n = None

    def build(self):
        X = self.store.vectors

        if len(X) == 0:
            raise ValueError("Cannot build IVF on an empty store")
        if self.nlist > len(X):
            raise ValueError("nlist cannot exceed number of vectors")

        train_X = _unit(X) if self.metric == "cosine" else X

        self.centroids, assignments = kmeans(
            train_X,
            self.nlist,
            seed=self.seed,
            sample_size=self.sample_size
        )

        self.inverted_lists = [
            np.flatnonzero(assignments == j)
            for j in range(self.nlist)
        ]

        self._built_n = len(self.store)

    def _get_nearest_lists(self, query):
        if self.centroids is None:
            raise RuntimeError("Build the index before searching")

        coarse_query = _unit(query) if self.metric == "cosine" else query

        distances = _squared_distances(
            coarse_query.reshape(1, -1),
            self.centroids
        )[0]

        return np.argsort(distances, kind="stable")

    def search(self, query, k, nprobe=1):
        """Search nearest clusters. nprobe is clamped to nlist."""
        if self.inverted_lists is None:
            raise RuntimeError("Build the index before searching")

        if len(self.store) != self._built_n:
            raise RuntimeError("VectorStore changed after IVF build; rebuild the index")

        query = np.asarray(query, dtype=np.float32)

        if query.ndim != 1 or query.shape[0] != self.store.dim:
            raise ValueError("Query dimension mismatch")
        if not np.all(np.isfinite(query)):
            raise ValueError("Query must contain only finite values")
        if not isinstance(k, (int, np.integer)) or k <= 0:
            raise ValueError("k must be a positive integer")
        if not isinstance(nprobe, (int, np.integer)) or nprobe <= 0:
            raise ValueError("nprobe must be a positive integer")

        nprobe = min(nprobe, self.nlist)
        nearest_lists = self._get_nearest_lists(query)

        selected = []
        candidates = np.empty(0, dtype=np.int64)

        for list_id in nearest_lists[:nprobe]:
            selected.append(self.inverted_lists[list_id])

        if selected:
            candidates = np.concatenate(selected)

        next_list = nprobe

        while len(candidates) < k and next_list < self.nlist:
            candidates = np.concatenate([
                candidates,
                self.inverted_lists[nearest_lists[next_list]]
            ])
            next_list += 1

        if len(candidates) == 0:
            return []

        candidates.sort()
        X = self.store.vectors[candidates]

        if self.metric == "euclidean":
            diff = X - query
            scores = np.sqrt(np.sum(diff * diff, axis=1))
            higher_is_better = False

        elif self.metric == "dot":
            scores = X @ query
            higher_is_better = True

        else:
            numerator = X @ query
            denominator = (
                np.linalg.norm(X, axis=1) * np.linalg.norm(query)
            )
            scores = np.divide(
                numerator,
                denominator,
                out=np.zeros_like(numerator),
                where=denominator != 0
            )
            higher_is_better = True

        positions = select_top_k(
            scores,
            higher_is_better,
            k,
            candidates
        )

        return [
            (self.store.ids[candidates[i]], float(scores[i]))
            for i in positions
        ]
