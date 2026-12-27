
import numpy as np


def select_top_k(scores, higher_is_better, k, row_indices):
    n = len(scores)
    k = min(k, n)

    if k == 0:
        return np.empty(0, dtype=np.int64)

    if higher_is_better:
        cutoff = np.partition(scores, n - k)[n - k]
        candidates = np.flatnonzero(scores >= cutoff)
        order = np.lexsort((row_indices[candidates], -scores[candidates]))
    else:
        cutoff = np.partition(scores, k - 1)[k - 1]
        candidates = np.flatnonzero(scores <= cutoff)
        order = np.lexsort((row_indices[candidates], scores[candidates]))

    return candidates[order[:k]]
