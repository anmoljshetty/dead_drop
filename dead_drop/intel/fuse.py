"""MERGE (12:15-12:40). Rules: sensors beat intel.
High-trust CLEAR/MINE reports -> soft priors for choosing risky cells ONLY.
Never override a percept-proven fact. Drop any report contradicted by KB."""
import csv
import os
from grid import all_cells, neighbours

def _parse_id(rid, report_probs):
    if rid in report_probs: return rid
    try:
        irid = int(rid)
        if irid in report_probs: return irid
    except ValueError:
        pass
    return None

def fused_beliefs(kb, report_probs=None, live_csv="data/intel_live.csv", file_prior_map=None, threshold=0.5):
    """Combine KB proven facts with ML report probabilities and file priors.
    Returns dict with mine_prob, file_prob, dropped (contradicted reports), used (accepted reports).
    """
    safe = kb.proven_safe()
    mines = kb.proven_mines()
    cands = kb.file_candidates()

    unknown_count = max(1, 64 - len(safe) - len(mines))
    base_mine = min(0.5, max(0.0, 4.0 - len(mines)) / unknown_count)
    p_mine = {c: (0.0 if c in safe else 1.0 if c in mines else base_mine) for c in all_cells()}

    # Boost mine probability for unproven neighbours of unsatisfied tremor cells
    for t in kb.tremor_cells:
        nbs = neighbours(t)
        if any(n in mines for n in nbs):
            continue
        unproven = [n for n in nbs if n not in safe]
        if unproven:
            pressure = 1.0 / len(unproven)
            for n in unproven:
                p_mine[n] = min(0.95, max(p_mine[n], pressure))

    # File distribution over remaining candidates
    p_file = {}
    for c in cands:
        p_file[c] = float(file_prior_map.get(c, 1.0)) if file_prior_map else 1.0

    dropped, used = [], []
    if report_probs and live_csv and os.path.exists(live_csv):
        with open(live_csv, newline="") as f:
            for row in csv.DictReader(f):
                key = _parse_id(row["report_id"], report_probs)
                if key is None:
                    continue
                prob = float(report_probs[key])
                cell = (int(row["row"]), int(row["col"]))
                claim = row["claim"].strip().upper()

                # Sensors beat intel: drop contradicted reports
                if (claim == "MINE" and cell in safe) or (claim == "CLEAR" and cell in mines) or (claim == "FILE" and cell not in cands):
                    dropped.append((key, claim, cell, "contradicted by KB"))
                    continue
                if prob < threshold:
                    continue

                used.append((key, claim, cell, round(prob, 3)))
                if claim == "MINE" and cell not in safe and cell not in mines:
                    p_mine[cell] = min(0.98, p_mine[cell] + (1.0 - p_mine[cell]) * 0.6 * prob)
                elif claim == "CLEAR" and cell not in safe and cell not in mines:
                    p_mine[cell] = max(0.02, p_mine[cell] * (1.0 - 0.7 * prob))
                elif claim == "FILE" and cell in p_file:
                    p_file[cell] *= (1.0 + 2.0 * prob)

    tot_f = sum(p_file.values()) or 1.0
    p_file = {c: v / tot_f for c, v in p_file.items()}
    return {"mine_prob": p_mine, "file_prob": p_file, "dropped": dropped, "used": used}
