# 4-HOUR PLAN  (code freeze 12:40 - zip due)
## 9:30-9:45  Brief: pull sim.py + CSVs into data/ and root. Run `python run_local.py mock`.
## LOGIC PAIR  (A = KB/inference, B = agent loop/BFS/trace)
9:45-10:30  A: grid encoding + tell() rules | B: agent.py loop, BFS, trace.log format
10:30-11:00 A: entails() by model checking over relevant cells | B: pick-cell heuristic (max candidates eliminated), carry home via visited
11:00-12:15 Level 2: unify -> forward_chain -> backward_chain (Safe(3,4)?, Retrievable?) -> 1 resolution proof
Milestone 11:00: Map A with ZERO risky moves. Milestone 12:15: Map B with proofs in trace.log.
## ML PAIR  (C = classifier, D = cluster/regress + report)
9:45-11:15  C: intel_history -> classifier, confusion matrix, ROC/AUC | D: sigint clustering
11:15-12:15 C: cost threshold + score intel_live | D: regression on ping_calibration -> estimate file from listening_posts
Milestone: functions return {cell: p} and a file-location prior.
## MERGE 12:15-12:40  everyone
fuse.py: intel only as PRIORS for tie-breaks / calculated risk. Sensors beat intel. Test Maps A & B. Fill README, ml_report.md. Zip: agent.py, kb/, intel/, trace.log, ml_report.md, README.md.
## Risk rules
- Fallback: if time runs short, ship Level 1 agent that works over a fancy one that crashes.
- Hidden map has NO provably safe move: pick lowest-mine-probability cell, only when actions left allow, log justification (needed for the 5 pts).
- Commit often; test from a clean clone before 12:30.
## Bonus (only if spare): belief map (P(mine) heatmap), MLP vs your classifier.

---
## PROGRESS (first ~25% done)
[x] Skeleton + mock sim + stress test (tools/stress_test.py)
[x] A: grid encoding, tell() percept rules, own unit-propagation inference (proven safe / mines / file candidates)
[x] B: agent loop, BFS over proven-safe cells, max-elimination target choice, carry home, trace.log (percept/TELL/ASK/proof/action)
[x] C: classifier (LogReg vs RandomForest) + confusion matrix, ROC (roc.png), AUC
[x] D: KMeans + silhouette -> file_prior()
Stress test (300 random mock maps): 0 deaths, 242 extracted, 58 stuck (no provable safe move -> needs risk block).
NEXT: entails() model checking, risk block, cost threshold, regression, FOL, resolution proof, fuse.
## PROGRESS (75% done)
[x] entails() via DPLL model checking, risk block, cost threshold, regression, fuse
[x] kb/fol.py: unify (occurs-check), forward_chain (fixpoint), backward_chain (proof trees); Safe / Reachable / Retrievable rules
[x] kb/resolution.py: set-of-support refutation; trace.log shows RESOLUTION proof of File(f) + FOL ASK Retrievable()
[x] PROOF lines in trace.log now FOL proofs (e.g. Safe(1,3) by R2[Visited(1,2), NoTremor(1,2)])
[x] fuse.py: exact P(mine) by model counting over tremor frontier (fixed deaths from flat 0.5 guess at (2,2))
Stress test (300 maps): before 26 deaths / 273 extracted / 1 stuck -> after 4 deaths / 294 extracted / 2 stuck.  `python tools/stress_test.py N`
NEXT (last 25%): real sim.py + CSVs, run_local real, ml_report.md numbers, README PEAS/roles, Map B trace.log, zip.
NOTE: ML tested on SYNTHETIC data (tools/make_synthetic_data.py); rerun with the real CSVs. Delete synthetic files first.

## PROGRESS (100% - code complete)
[x] Kit integrated: sim.py, maps/, data/. Agent reads intel via sim.data_path / sim.map_path
[x] Real maps: A extracted in 15 actions, B in 71 (trace.log = map B), ~7 s/map (limit 30 s)
[x] Speed: 33 s -> 7 s (file candidates without per-cell DPLL, memoised KB queries, FOL arg index)
[x] ML on real data: logreg AUC 0.787, threshold 0.65, regression R^2 0.974; prior top cell = true file on A and B
[x] Exploration ordered by file-prior mass (A 33->15, B 79->71 actions)
[x] ml_report.md + roc.png (tools/make_report.py), models.pkl (tools/train_models.py)
[x] README (PEAS + justifications), UI replays of real maps, tools/make_zip.py, zip tested standalone with the kit
TODO (team): fill team name + roles in README.md, then `python tools/make_zip.py` and submit.
