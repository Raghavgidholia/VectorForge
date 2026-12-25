
import numpy as np


class FlatIndex:
    def __init__(self, store, metric: str):
        if metric not in ("cosine", "euclidean", "dot"):
            raise ValueError("Metric not recognized")

        self.store = store
        self.metric = metric

    def search(self, query, k):
        X = self.store.vectors
        q = np.asarray(query, dtype=np.float32)

        if q.shape != (self.store.dim,):
            raise ValueError("Query dimension mismatch")

        if k <= 0 or len(X) == 0:
            return []

        k = min(k, len(X))

        if self.metric == "euclidean":
            diff = X - q
            scores = np.sum(diff * diff, axis=1)
            rank_scores = scores

        elif self.metric == "dot":
            scores = X @ q
            rank_scores = -scores

        else:
            x_norms = np.sqrt(np.sum(X * X, axis=1))
            q_norm = np.sqrt(np.sum(q * q))
            norms = x_norms * q_norm

            scores = np.divide(
                X @ q,
                norms,
                out=np.zeros(len(X), dtype=np.float32),
                where=norms != 0
            )

            rank_scores = -scores

        cutoff = np.partition(rank_scores, k - 1)[k - 1]

        better = np.flatnonzero(rank_scores < cutoff)
        tied = np.flatnonzero(rank_scores == cutoff)

        remaining = k - len(better)
        candidates = np.concatenate((better, tied[:remaining]))

        order = np.lexsort((candidates, rank_scores[candidates]))
        idx = candidates[order]

        results = []

        for i in idx:
            score = float(scores[i])

            if self.metric == "euclidean":
                score = float(np.sqrt(score))

            results.append((self.store.ids[i], score))

        return results
