"""Entry point: run(sim). Loop: percept -> TELL -> ASK -> BFS plan -> act -> trace.
Moves through proven-safe cells first; falls back to lowest-risk fused belief cell when stuck."""
import os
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

def _load_default_intel():
    """Load ML report probabilities and file prior if real/synthetic data CSVs exist."""
    if not os.path.exists("data/intel_history.csv") or not os.path.exists("data/intel_live.csv"):
        return {}
    try:
        from intel.classifier import train, score_reports
        from intel.threshold import best_threshold
        model, res = train()
        best = res["best"]
        t, _ = best_threshold(res["y_test"], res[best]["p"])
        probs = score_reports(model)
        prior = None
        if os.path.exists("data/sigint_pings.csv"):
            from intel.cluster import file_prior
            prior = file_prior()
        return {"report_probs": probs, "file_prior_map": prior, "threshold": t}
    except Exception:
        return {}

def choose_target(pos, safe, visited, cands, file_prob=None):
    """Unvisited proven-safe cell that would rule out the most file candidates (cands within 2 of it)."""
    best, best_key = None, None
    for c in safe - visited:
        path = bfs(pos, {c}, safe)
        if path is None: continue
        gain = sum(1 for f in cands if manhattan(f, c) <= 2)
        fp = file_prob.get(c, 0.0) if file_prob else 0.0
        key = (-gain, -fp, len(path))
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
    intel_cfg = _load_default_intel() if intel is None else intel
    p = sim.reset()
    step = 0
    while not p["mission_over"]:
        kb.note_tremor(p["pos"], p["tremor"])
        kb.tell(p["pos"], p["tremor"], p["signal"], p["has_file"])
        fol.tell_percept(p["pos"], p["tremor"], "NONE" if p["has_file"] else p["signal"])
        safe, mines, cands = kb.proven_safe(), kb.proven_mines(), kb.file_candidates()
        for c in safe: fol.add_fact(("ProvenSafe", c))
        if record is not None:
            b = fused_beliefs(kb, **intel_cfg)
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
            beliefs = fused_beliefs(kb, **intel_cfg)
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
