"""Cost-based threshold. Costs: mine -50, file not retrieved -30, wasted action -1.
Trusting a wrong CLEAR report ~ -50 ; ignoring a right FILE report ~ -30/-detour.
"""
import numpy as np

def best_threshold(y_true, p, cost_fp=50.0, cost_fn=30.0):
    """Choose probability threshold minimizing expected cost on validation set.
    Returns (best_t, min_expected_cost).
    """
    y = np.asarray(y_true, dtype=int)
    probs = np.asarray(p, dtype=float)
    best_t, min_cost = 0.5, float("inf")
    for t in np.linspace(0.05, 0.95, 91):
        pred = (probs >= t).astype(int)
        fp = int(np.sum((pred == 1) & (y == 0)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        cost = (fp * cost_fp + fn * cost_fn) / max(len(y), 1)
        if cost < min_cost:
            min_cost, best_t = float(cost), float(round(t, 3))
    return best_t, min_cost
