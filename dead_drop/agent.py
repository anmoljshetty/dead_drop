"""Entry point: run(sim). Loop: percept -> TELL -> ASK -> BFS plan -> act -> trace.
Moves through proven-safe cells first; falls back to lowest-risk fused belief cell when stuck."""
import os, sys
from collections import deque
from grid import *
from kb.propositional import PropKB
from kb.fol import FOLKB, proof_str
from kb.resolution import file_proof, proof_lines
from intel.fuse import fused_beliefs

def fol_safe_proof(fol, kb, cell):
    """Level 2 proof line for Safe(cell): FOL backward chaining, falling back to the Level 1 reason."""
    r = fol.prove(("Safe", cell))
    if r and r[1][1].startswith("R6"):           # only provable via the propositional bridge
        return f"{proof_str(r[1])}  [{kb.justify_safe(cell)}]"
    return proof_str(r[1]) if r else kb.justify_safe(cell)

def log_file_located(T, kb, fol, f):
    """Once the file cell is known: resolution proof of File(f), then FOL query Retrievable()."""
    steps = file_proof(kb, f)
    if kb.file_known == f:
        T(f"RESOLUTION  File{f} observed directly (FOUND_FILE percept) - no proof needed")
    elif steps:
        T(f"RESOLUTION  KB |= File{f}  (refutation of ~File{f}):")
        for line in proof_lines(steps): T("    " + line)
    else:
        T(f"RESOLUTION  File{f} pinned by DPLL model checking (no short signal-only refutation)")
    fol.add_fact(("FileAt", f))
    derived = fol.forward_chain()        # derives Reachable(.) for all cells joined to MP by Safe cells
    fol.retract(("Retrievable",))        # re-derive the goal by backward chaining so the proof is shown
    r = fol.prove(("Retrievable",))
    for d in derived: fol.retract(d)     # keep only base facts, so later Safe() proofs show their rules
    T(f"FOL ASK Retrievable() -> {'YES: ' + proof_str(r[1]) if r else 'not yet (no proven-safe path)'}")

def bfs(start, goals, allowed):
    """Shortest path over `allowed` cells; returns list of cells (excl. start) or None."""
    q, prev = deque([start]), {start: None}
    while q:
        u = q.popleft()
        if u in goals and u != start:
            path = []
            while u != start: path.append(u); u = prev[u]
            return path[::-1]
        for v in neighbours(u):
            if v in allowed and v not in prev: prev[v] = u; q.append(v)
    return None

_INTEL_CACHE = {}

def _combine_priors(*priors):
    """Product of file-location priors (each {cell: p}), renormalised. None entries are skipped."""
    priors = [p for p in priors if p]
    if not priors: return None
    out = {c: 1.0 for c in all_cells()}
    for p in priors:
        for c in out: out[c] *= p.get(c, 0.0) + 1e-6
    tot = sum(out.values())
    return {c: v / tot for c, v in out.items()}

MODELS_PKL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "intel", "models.pkl")

def _paths(sim):
    """Kit sims expose data_path (shared training data) / map_path (this map's intel).
    The mock sim does not: fall back to grid.D (data/ folder)."""
    dp = getattr(sim, "data_path", D)
    mp = getattr(sim, "map_path", D)
    return dp, mp

def _trained_models(dp):
    """(classifier, threshold, regression) - loaded from intel/models.pkl (made by
    tools/train_models.py) so the agent stays inside the 30 s/map limit; else trained now."""
    if "models" in _INTEL_CACHE: return _INTEL_CACHE["models"]
    out = None
    if os.path.exists(MODELS_PKL):
        try:
            import pickle
            with open(MODELS_PKL, "rb") as f: m = pickle.load(f)
            out = (m["classifier"], m["threshold"], m["regression"])
        except Exception as e:
            print(f"[intel] models.pkl unusable ({e}); retraining", file=sys.stderr)
    if out is None:
        from intel.classifier import train
        from intel.threshold import best_threshold
        from intel.regression import fit
        clf, res = train(dp("intel_history.csv"), plot=None)
        t, _ = best_threshold(res["y_test"], res[res["best"]]["p"])
        out = (clf, t, fit(dp("ping_calibration.csv"))[0])
    _INTEL_CACHE["models"] = out
    return out

def _load_default_intel(sim):
    """ML intel for this map: report trust scores + combined file-location prior.
    Any missing file / failure degrades gracefully to the pure-logic agent."""
    dp, mp = _paths(sim)
    key = mp("")
    if key in _INTEL_CACHE: return _INTEL_CACHE[key]
    cfg, priors = {}, []
    try:
        clf, t, reg = _trained_models(dp)
    except Exception as e:
        print(f"[intel] no models: {e}", file=sys.stderr); clf = reg = None
    if clf is not None and os.path.exists(mp("intel_live.csv")):
        try:
            from intel.classifier import score_reports
            cfg = {"report_probs": score_reports(clf, mp("intel_live.csv")), "threshold": t,
                   "live_csv": mp("intel_live.csv")}
        except Exception as e:
            print(f"[intel] live scoring skipped: {e}", file=sys.stderr)
    if os.path.exists(mp("sigint_pings.csv")):
        try:
            from intel.cluster import file_prior
            priors.append(file_prior(mp("sigint_pings.csv")))
        except Exception as e:
            print(f"[intel] clustering skipped: {e}", file=sys.stderr)
    if reg is not None and os.path.exists(mp("listening_posts.csv")):
        try:
            from intel.regression import estimate_file
            priors.append(estimate_file(reg, mp("listening_posts.csv")))
        except Exception as e:
            print(f"[intel] regression prior skipped: {e}", file=sys.stderr)
    prior = _combine_priors(*priors)
    if prior: cfg["file_prior_map"] = prior
    _INTEL_CACHE[key] = cfg
    return cfg

def choose_target(pos, safe, visited, cands, file_prob=None):
    """Unvisited proven-safe cell to explore next. Ranks by the file-prior MASS of the candidates
    within 2 of the cell (what one signal reading there would confirm or rule out), then by how
    many candidates that is, then stepping onto a candidate itself, then path length.
    With no ML prior the mass is uniform, so this reduces to 'rule out the most candidates'."""
    best, best_key = None, None
    for c in safe - visited:
        path = bfs(pos, {c}, safe)
        if path is None: continue
        near = [f for f in cands if manhattan(f, c) <= 2]
        fp = file_prob.get(c, 0.0) if file_prob else 0.0
        mass = sum(file_prob.get(f, 0.0) for f in near) if file_prob else len(near)
        key = (-round(mass, 9), -len(near), -fp, len(path))
        if best_key is None or key < best_key: best, best_key = (c, path), key
    return best

def choose_risky_target(pos, safe, mines, visited, cands, beliefs, actions_left):
    """Pick reachable unproven frontier cell with lowest P(mine) when no safe move exists."""
    p_mine, p_file = beliefs["mine_prob"], beliefs["file_prob"]
    best, best_key = None, None
    for c in all_cells():
        if c in safe or c in mines or c in visited:
            continue
        path = bfs(pos, {c}, safe | {c})
        if path is None:
            continue
        if len(path) + manhattan(c, MP) > actions_left:
            continue
        gain = sum(1 for f in cands if manhattan(f, c) <= 2)
        key = (p_mine[c], -p_file.get(c, 0.0), -gain, len(path))
        if best_key is None or key < best_key:
            best, best_key = (c, path), key
    return best

def run(sim, trace_path="trace.log", intel=None, record=None):
    """record: optional list; if given, one snapshot dict per step is appended (used by the UI replay)."""
    tr = open(trace_path, "w")
    def T(*a):
        print(*a, file=tr, flush=True)
        if record: record[-1]["log"].append(" ".join(str(x) for x in a))
    kb = PropKB()
    fol = FOLKB()
    file_logged = False
    intel_cfg = _load_default_intel(sim) if intel is None else intel
    if intel_cfg.get("report_probs"):
        rp, t = intel_cfg["report_probs"], intel_cfg.get("threshold", 0.5)
        T(f"INTEL   trust threshold={t:.2f} (cost-based); trusted reports: "
          + ", ".join(f"{k}={v:.2f}" for k, v in sorted(rp.items()) if v >= t))
    if intel_cfg.get("file_prior_map"):
        top = sorted(intel_cfg["file_prior_map"].items(), key=lambda kv: -kv[1])[:3]
        T("INTEL   file prior (SIGINT clusters x ping regression) top cells: "
          + ", ".join(f"{c}={p:.2f}" for c, p in top) + "  [tie-breaks only; sensors win]")
    p = sim.reset()
    step = 0
    while not p["mission_over"]:
        kb.note_tremor(p["pos"], p["tremor"])
        kb.tell(p["pos"], p["tremor"], p["signal"], p["has_file"])
        fol.tell_percept(p["pos"], p["tremor"], "NONE" if p["has_file"] else p["signal"])
        safe, mines, cands = kb.proven_safe(), kb.proven_mines(), kb.file_candidates()
        for c in safe: fol.add_fact(("ProvenSafe", c))
        if record is not None:
            b = fused_beliefs(kb, safe=safe, mines=mines, cands=cands, **intel_cfg)
            record.append(dict(step=step, pos=p["pos"], tremor=p["tremor"], signal=p["signal"],
                has_file=p["has_file"], left=p["actions_left"], safe=sorted(safe), mines=sorted(mines),
                cands=sorted(cands), visited=sorted(kb.visited), tremor_cells=sorted(kb.tremor_cells),
                mine_prob={f"{r},{c}": round(v, 3) for (r, c), v in b["mine_prob"].items()}, log=[]))
        T(f"--- step {step} ---")
        T(f"PERCEPT pos={p['pos']} tremor={p['tremor']} signal={p['signal']} has_file={p['has_file']} left={p['actions_left']}")
        T("TELL   ", "; ".join(kb.told[:6]) + (" ..." if len(kb.told) > 6 else ""))
        T(f"ASK     safe={len(safe)} mines={sorted(mines)} file_candidates={len(cands)}{sorted(cands) if len(cands)<=6 else ''}")
        if len(cands) == 1 and not file_logged:
            log_file_located(T, kb, fol, next(iter(cands))); file_logged = True
        step += 1
        if p["has_file"] and p["pos"] == MP:
            T("ACTION  EXTRACT (carrying file, at MP)"); p = sim.step(("EXTRACT",)); continue
        if p["has_file"]:
            path = bfs(p["pos"], {MP}, safe)
            why = "carry file home along proven-safe cells"
            nxt = path[0] if path else None
            proof_line = f"{nxt} is safe: {fol_safe_proof(fol, kb, nxt)}" if nxt else ""
        else:
            beliefs = fused_beliefs(kb, safe=safe, mines=mines, cands=cands, **intel_cfg)
            tgt = choose_target(p["pos"], safe, kb.visited, cands, beliefs["file_prob"])
            if tgt:
                path = tgt[1]
                nxt = path[0]
                why = f"go to {tgt[0]}: {kb.justify_safe(tgt[0])}"
                proof_line = f"{nxt} is safe: {fol_safe_proof(fol, kb, nxt)}"
            else:
                rtgt = choose_risky_target(p["pos"], safe, mines, kb.visited, cands, beliefs, p["actions_left"])
                path = rtgt[1] if rtgt else None
                nxt = path[0] if path else None
                if nxt:
                    pm = beliefs["mine_prob"][nxt]
                    pf = beliefs["file_prob"].get(nxt, 0.0)
                    why = f"calculated risk to {rtgt[0]} (P(mine)={pm:.3f}, P(file)={pf:.3f})"
                    proof_line = f"{nxt} is unproven; calculated risk: P(mine)={pm:.3f}, P(file)={pf:.3f}"
        if not path:
            T("ACTION  none - no reachable move within actions_left"); break
        T(f"PROOF   {proof_line}")
        T(f"ACTION  MOVE {direction(p['pos'], nxt)}  ({why})")
        p = sim.step(("MOVE", direction(p["pos"], nxt)))
    T(f"END alive={p['agent_alive']} has_file={p['has_file']} last={p['last_result']} actions_left={p['actions_left']}")
    tr.close()
    return p
