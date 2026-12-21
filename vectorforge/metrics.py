import numpy as np 

def _check(a, b):
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")

def dotproduct(a,b):
    _check(a,b)
    return np.sum(a*b)

def cosinefun(a,b):
    _check(a,b)
    na=float(np.sqrt(np.sum(a*a)))
    nb=float(np.sqrt(np.sum(b*b)))
    if na==0 or nb==0:
        return 0
    
    return np.dot(a,b)/(na*nb)

def euclidean(a, b):
    _check(a, b)
    diff = a - b
    return float(np.sqrt(np.sum(diff * diff)))

    