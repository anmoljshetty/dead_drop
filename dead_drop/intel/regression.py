"""ping_calibration.csv: fit strength_dbm ~ distance + foliage (LinearRegression).
Invert on listening_posts.csv -> estimated distance from each post -> trilaterate file.
Report R^2/RMSE."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, root_mean_squared_error
from grid import all_cells, D

FEATURES = ["distance", "foliage"]

def fit(csv=None):
    """Fit LinearRegression for strength_dbm ~ distance + foliage. Returns (model, metrics_dict)."""
    df = pd.read_csv(csv or D("ping_calibration.csv"))
    X, y = df[FEATURES], df["strength_dbm"]
    model = LinearRegression().fit(X, y)
    pred = model.predict(X)
    return model, {"r2": float(r2_score(y, pred)), "rmse": float(root_mean_squared_error(y, pred))}

def estimate_file(model, posts_csv=None, sigma=1.5):
    """Invert regression on listening_posts.csv and return normalized {(row, col): prior} over grid."""
    posts = pd.read_csv(posts_csv or D("listening_posts.csv"))
    w_dist, w_fol = model.coef_
    intercept = model.intercept_
    est = []
    for _, row in posts.iterrows():
        d = (row["strength_dbm"] - w_fol * row["foliage"] - intercept) / w_dist
        est.append((int(row["row"]), int(row["col"]), max(0.0, float(d))))
    scores = {}
    for (r, c) in all_cells():
        err = sum((np.hypot(r - pr, c - pc) - d_hat) ** 2 for pr, pc, d_hat in est)
        scores[(r, c)] = float(np.exp(-err / (2 * sigma ** 2)))
    tot = sum(scores.values()) or 1.0
    return {k: v / tot for k, v in scores.items()}
