"""ML pair 1: P(report accurate) from intel_history.csv.
Outputs: confusion matrix, ROC curve (roc.png), AUC. Compares LogReg vs RandomForest on a held-out test set."""
import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

CAT, NUM = ["claim", "source"], ["age_hrs", "corroborations", "signal"]

def _pipe(clf):
    pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), CAT), ("n", StandardScaler(), NUM)])
    return Pipeline([("pre", pre), ("clf", clf)])

def train(history_csv="data/intel_history.csv", plot="roc.png", seed=0):
    df = pd.read_csv(history_csv)
    Xtr, Xte, ytr, yte = train_test_split(df[CAT+NUM], df["accurate"], test_size=.3, stratify=df["accurate"], random_state=seed)
    models = {"logreg": _pipe(LogisticRegression(max_iter=1000)),
              "forest": _pipe(RandomForestClassifier(200, min_samples_leaf=5, random_state=seed))}
    res = {}
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.figure(figsize=(4.5, 4))
    for name, m in models.items():
        m.fit(Xtr, ytr); p = m.predict_proba(Xte)[:, 1]
        res[name] = dict(auc=roc_auc_score(yte, p), cm=confusion_matrix(yte, p >= .5), p=p)
        fpr, tpr, _ = roc_curve(yte, p); plt.plot(fpr, tpr, label=f"{name} AUC={res[name]['auc']:.2f}")
    plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend(); plt.title("ROC"); plt.tight_layout(); plt.savefig(plot, dpi=120)
    best = max(res, key=lambda k: res[k]["auc"])
    return models[best], dict(best=best, y_test=yte.values, **{k: {"auc": v["auc"], "cm": v["cm"].tolist(), "p": v["p"]} for k, v in res.items()})

def score_reports(model, live_csv="data/intel_live.csv"):
    """TODO (11:15): returns {report_id: P(accurate)} for the 14 live reports."""
    df = pd.read_csv(live_csv)
    return dict(zip(df["report_id"], model.predict_proba(df[CAT+NUM])[:, 1]))

if __name__ == "__main__":
    m, r = train()
    for k in ("logreg", "forest"): print(k, "AUC=%.3f" % r[k]["auc"], "confusion@0.5 =", r[k]["cm"])
    print("best:", r["best"])
