import numpy as np


def _squared_distances(X, C):
    x2 = np.sum(X * X, axis=1)[:, None]
    c2 = np.sum(C * C, axis=1)[None, :]
    d = x2 - 2.0 * (X @ C.T) + c2
    return np.maximum(d, 0.0)


def _assign(X, C, chunk_size=50000):
    assignments = np.empty(X.shape[0], dtype=np.int64)
    for start in range(0, X.shape[0], chunk_size):
        stop = start + chunk_size
        d = _squared_distances(X[start:stop], C)
        assignments[start:stop] = np.argmin(d, axis=1)
    return assignments


def kmeans(X, k, max_iter=50, seed=0, tol=1e-4, sample_size=50000,
           return_history=False):
    X = np.asarray(X, dtype=np.float32)

    if X.ndim != 2:
        raise ValueError("X must be a 2D array")
    n, d = X.shape
    if n == 0:
        raise ValueError("No data points")
    if d == 0:
        raise ValueError("No features")
    if k <= 0 or k > n:
        raise ValueError("Invalid value of k")
    if max_iter <= 0 or tol < 0 or not np.isfinite(tol):
        raise ValueError("Invalid iteration or tolerance value")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite values")
    if sample_size is not None and sample_size <= 0:
        raise ValueError("sample_size must be positive")

    rng = np.random.default_rng(seed)

    if sample_size is not None and n > sample_size:
        if sample_size < k:
            raise ValueError("sample_size must be at least k")
        train_X = X[rng.choice(n, size=sample_size, replace=False)]
    else:
        train_X = X

    init = rng.choice(train_X.shape[0], size=k, replace=False)
    centroids = train_X[init].copy()
    inertia_history = []

    for _ in range(max_iter):
        distances = _squared_distances(train_X, centroids)
        assignments = np.argmin(distances, axis=1)
        nearest = distances[np.arange(len(train_X)), assignments]
        inertia_history.append(float(np.sum(nearest)))

        new_centroids = np.empty_like(centroids)
        empty = []
        for j in range(k):
            members = train_X[assignments == j]
            if len(members) > 0:
                new_centroids[j] = members.mean(axis=0)
            else:
                empty.append(j)

        if empty:
            worst_first = np.argsort(-nearest)[: len(empty)]
            for j, row in zip(empty, worst_first):
                new_centroids[j] = train_X[row]

        movement = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids

        if movement < tol:
            break

    assignments = _assign(X, centroids)

    if return_history:
        return centroids, assignments, inertia_history
    return centroids, assignments