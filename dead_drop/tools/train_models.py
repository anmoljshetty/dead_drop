"""Train the intel models once and save them to intel/models.pkl (shipped in the zip).
The agent loads this file, so the scorer's 30 s/map budget is not spent on training.
Usage:  python tools/train_models.py      (reads data/intel_history.csv, data/ping_calibration.csv)"""
import os, pickle, sys
sys.path.insert(0, ".")
from intel.classifier import train
from intel.threshold import best_threshold
from intel.regression import fit

def main(data="data", out="intel/models.pkl"):
    clf, res = train(os.path.join(data, "intel_history.csv"), plot=None)
    t, cost = best_threshold(res["y_test"], res[res["best"]]["p"])
    reg, met = fit(os.path.join(data, "ping_calibration.csv"))
    with open(out, "wb") as f:
        pickle.dump({"classifier": clf, "classifier_name": res["best"], "threshold": t, "regression": reg}, f)
    print(f"saved {out}: classifier={res['best']} AUC={res[res['best']]['auc']:.3f} "
          f"threshold={t} regression R2={met['r2']:.3f}")

if __name__ == "__main__":
    main()
