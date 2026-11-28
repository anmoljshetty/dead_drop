"""Creates SYNTHETIC stand-ins in data/ so ML code can be tested before the real CSVs arrive.
Never overwrites real files. Delete these once the organisers' kit is copied in."""
import os, numpy as np, pandas as pd
rng = np.random.default_rng(1); os.makedirs("data", exist_ok=True)
def w(name, df):
    if not os.path.exists(f"data/{name}"): df.to_csv(f"data/{name}", index=False)
n = 600; src = rng.choice(["DRONE","INFORMANT","SIGINT","SATELLITE"], n)
q = {"DRONE":.8,"INFORMANT":.45,"SIGINT":.65,"SATELLITE":.7}
age = rng.uniform(0, 48, n); corr = rng.integers(0, 4, n); sig = rng.uniform(0, 1, n)
p = np.clip(np.array([q[s] for s in src]) - age/150 + corr*.07 + (sig-.5)*.3, .02, .98)
w("intel_history.csv", pd.DataFrame(dict(report_id=range(n), row=rng.integers(1,9,n), col=rng.integers(1,9,n),
   claim=rng.choice(["MINE","CLEAR","FILE"], n), source=src, age_hrs=age.round(1), corroborations=corr,
   signal=sig.round(2), accurate=(rng.random(n) < p).astype(int))))
pts = np.vstack([rng.normal([6,3],.7,(25,2)), rng.normal([3,7],.7,(17,2))])
w("sigint_pings.csv", pd.DataFrame(dict(x=pts[:,0].round(2), y=pts[:,1].round(2))))
