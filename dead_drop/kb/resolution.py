"""Resolution refutation (OWN code). Clauses are frozensets of literals (name, cell, sign) - same
literal format as kb/propositional.py. Strategy: set-of-support (every resolution uses a clause
descended from the negated goal) + unit preference, so proofs stay short and readable.
Main use: prove where the file is from the signal readings (File(f) pinned by STRONG/WEAK/NONE)."""

def lit_str(l): return ("" if l[2] else "~") + f"{l[0]}{l[1]}"
def clause_str(c): return "{}" if not c else " v ".join(sorted(lit_str(l) for l in c))
def _neg(l): return (l[0], l[1], not l[2])

def resolve(c1, c2):
    """All resolvents of two clauses (tautologies dropped)."""
    out = []
    for l in c1:
        if _neg(l) in c2:
            r = (c1 - {l}) | (c2 - {_neg(l)})
            if not any(_neg(x) in r for x in r): out.append(frozenset(r))
    return out

def refute(clauses, negated_goal, max_steps=5000):
    """Prove KB |= goal by deriving {} from KB + negated_goal.
    Returns list of steps (resolvent, parent1, parent2) ending in the empty clause, or None."""
    kb = [frozenset(c) for c in clauses]
    sos = [frozenset(c) for c in negated_goal]
    parent = {c: None for c in kb + sos}
    seen = set(parent)
    steps = 0
    while sos and steps < max_steps:
        sos.sort(key=len)                      # unit preference
        a = sos.pop(0)
        for b in sorted(kb + list(parent), key=len):
            for r in resolve(a, b):
                steps += 1
                if r in seen: continue
                seen.add(r); parent[r] = (a, b); sos.append(r)
                if not r: return _trace(r, parent)
    return None

def _trace(empty, parent):
    """Walk back from {} and list only the steps used, in derivation order."""
    order, stack, done = [], [empty], set()
    while stack:
        c = stack.pop()
        if c in done or parent.get(c) is None: continue
        done.add(c); order.append(c); stack.extend(parent[c])
    return [(c, *parent[c]) for c in reversed(order)]

def proof_lines(steps):
    return [f"{i+1}. {clause_str(p1)}  +  {clause_str(p2)}  =>  {clause_str(r)}" for i, (r, p1, p2) in enumerate(steps)]

def file_proof(kb, f):
    """Refutation proof that File(f) holds, using only signal-derived File clauses from a PropKB.
    Picks the smallest positive File clause containing f (a STRONG/WEAK reading) plus unit ~File facts."""
    # signal clauses only (STRONG/WEAK give <= 8 cells); skip the 64-cell "at least one File" axiom
    pos = [c for c in kb.clauses if len(c) <= 8 and all(l[0] == "File" and l[2] for l in c) and ("File", f, True) in c]
    if not pos: return None
    d = min(pos, key=len)
    units = [c for c in kb.clauses if len(c) == 1 and next(iter(c)) in {("File", x[1], False) for x in d if x[1] != f}]
    return refute([d] + units, [frozenset([("File", f, False)])])

if __name__ == "__main__":
    # Demo: STRONG at (2,2) => File in {(1,2),(3,2),(2,1),(2,3)}; NONE readings rule out 3 of them.
    F = lambda c, s=True: ("File", c, s)
    kb = [frozenset([F((1, 2)), F((3, 2)), F((2, 1)), F((2, 3))]),
          frozenset([F((1, 2), False)]), frozenset([F((2, 1), False)]), frozenset([F((3, 2), False)])]
    for line in proof_lines(refute(kb, [frozenset([F((2, 3), False)])])): print(line)
