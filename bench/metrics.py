
def recall_at_k(exact, approx, k):
    return len(set(exact[:k]) & set(approx[:k])) / k
