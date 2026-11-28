"""LEVEL 2 - First-order Horn clauses, unification, forward + backward chaining. OWN code.
Facts are tuples: ("Visited",(3,4)), ("NoTremor",(3,4)), ("Adjacent",(3,4),(3,5)) ...
Variables: strings starting with '?'. Constants: cells (row,col) or atoms.
Rules (Horn, head <= body):
  Safe(?x)        <= Visited(?x)
  Safe(?x)        <= Adjacent(?x,?y) & Visited(?y) & NoTremor(?y)
  Eliminated(?x)  <= Visited(?y) & NoSignal(?y) & Within2(?x,?y)
  Reachable(MP)
  Reachable(?x)   <= Safe(?x) & Adjacent(?x,?y) & Reachable(?y)
  Retrievable()   <= FileAt(?f) & Reachable(?f)
  Safe(?x)        <= ProvenSafe(?x)          (imported from the propositional KB)
"""
from itertools import count
from grid import MP, all_cells, neighbours, manhattan

def is_var(t): return isinstance(t, str) and t.startswith("?")

def _walk(t, theta):
    while is_var(t) and t in theta: t = theta[t]
    return t

def _occurs(v, t, theta):
    t = _walk(t, theta)
    if t == v: return True
    return isinstance(t, tuple) and any(_occurs(v, a, theta) for a in t)

def unify(x, y, theta):
    """Most general unifier extending theta, or None. Handles vars and nested tuples, with occurs-check."""
    if theta is None: return None
    x, y = _walk(x, theta), _walk(y, theta)
    if x == y: return theta
    if is_var(x):
        return None if _occurs(x, y, theta) else {**theta, x: y}
    if is_var(y):
        return None if _occurs(y, x, theta) else {**theta, y: x}
    if isinstance(x, tuple) and isinstance(y, tuple) and len(x) == len(y):
        for a, b in zip(x, y):
            theta = unify(a, b, theta)
            if theta is None: return None
        return theta
    return None

def subst(theta, t):
    t = _walk(t, theta)
    if isinstance(t, tuple): return tuple(subst(theta, a) for a in t)
    return t

def _vars(t):
    if is_var(t): return {t}
    if isinstance(t, tuple): return set().union(*(_vars(a) for a in t)) if t else set()
    return set()

class Rule:
    def __init__(self, name, head, body): self.name, self.head, self.body = name, head, body
    def __repr__(self): return f"{fmt(self.head)} <= {' & '.join(fmt(b) for b in self.body)}"

_fresh = count()
def _standardize(rule):
    """Rename rule variables apart (needed for backward chaining recursion)."""
    k = next(_fresh)
    ren = {v: f"{v}_{k}" for v in _vars((rule.head,) + tuple(rule.body))}
    return Rule(rule.name, subst(ren, rule.head), [subst(ren, b) for b in rule.body])

def fmt(f):
    """("Safe",(3,4)) -> Safe(3,4) ; ("Adjacent",(1,1),(1,2)) -> Adjacent((1,1),(1,2))"""
    args = f[1:]
    if len(args) == 1 and isinstance(args[0], tuple): return f"{f[0]}{args[0]}"
    return f"{f[0]}({','.join(str(a) for a in args)})"

DEFAULT_RULES = [
    Rule("R1 visited=>safe", ("Safe", "?x"), [("Visited", "?x")]),
    Rule("R2 no-tremor", ("Safe", "?x"), [("Adjacent", "?x", "?y"), ("Visited", "?y"), ("NoTremor", "?y")]),
    Rule("R3 no-signal", ("Eliminated", "?x"), [("Visited", "?y"), ("NoSignal", "?y"), ("Within2", "?x", "?y")]),
    # Safe first so backward chaining only recurses through safe cells (else exponential path search)
    Rule("R4 reach", ("Reachable", "?x"), [("Safe", "?x"), ("Adjacent", "?x", "?y"), ("Reachable", "?y")]),
    Rule("R5 retrievable", ("Retrievable",), [("FileAt", "?f"), ("Reachable", "?f")]),
    # Bridge from Level 1: cells the propositional KB proved mine-free (DPLL) count as Safe.
    Rule("R6 prop-KB", ("Safe", "?x"), [("ProvenSafe", "?x")]),
]

class FOLKB:
    def __init__(self, rules=None, geometry=True):
        self.facts, self.rules = set(), list(rules if rules is not None else DEFAULT_RULES)
        self._idx = {}       # predicate -> facts
        self._arg = {}       # (predicate, arg position, value) -> facts
        if geometry:
            for c in all_cells():
                for n in neighbours(c): self.add_fact(("Adjacent", c, n))
                for d in all_cells():
                    if manhattan(c, d) <= 2: self.add_fact(("Within2", c, d))
            self.add_fact(("Reachable", MP))

    def add_fact(self, f):
        if f not in self.facts:
            self.facts.add(f); self._idx.setdefault(f[0], set()).add(f)
            for i, a in enumerate(f[1:]): self._arg.setdefault((f[0], i, a), set()).add(f)
            return True
        return False

    def retract(self, f):
        self.facts.discard(f); self._idx.get(f[0], set()).discard(f)
        for i, a in enumerate(f[1:]): self._arg.get((f[0], i, a), set()).discard(f)

    def tell_percept(self, pos, tremor, signal):
        self.add_fact(("Visited", pos))
        if not tremor: self.add_fact(("NoTremor", pos))
        if signal == "NONE": self.add_fact(("NoSignal", pos))

    # ---- forward chaining: naive fixpoint with predicate index ----
    def _match_body(self, body, theta):
        if not body: yield theta; return
        first, rest = body[0], body[1:]
        g = subst(theta, first)
        if not _vars(g):                                  # ground literal: O(1) membership test
            if g in self.facts: yield from self._match_body(rest, theta)
            return
        for f in self._candidates(g):
            t2 = unify(first, f, theta)
            if t2 is not None: yield from self._match_body(rest, t2)

    def _candidates(self, g):
        """Facts that could unify with g: use the smallest argument index for a bound argument."""
        best = self._idx.get(g[0], set())
        for i, a in enumerate(g[1:]):
            if not _vars(a):
                s = self._arg.get((g[0], i, a), set())
                if len(s) < len(best): best = s
        return list(best)

    def forward_chain(self):
        """Apply rules to fixpoint; return set of newly derived facts."""
        new_all = set()
        while True:
            new = set()
            for r in self.rules:
                # order body so that small/selective predicates bind variables first
                body = sorted(r.body, key=lambda b: len(self._idx.get(b[0], ())))
                for th in self._match_body(body, {}):
                    h = subst(th, r.head)
                    if h not in self.facts: new.add(h)
            if not new: return new_all
            for f in new: self.add_fact(f)
            new_all |= new

    # ---- backward chaining: depth-first SLD with loop check; yields (theta, proof) ----
    def backward_chain(self, goal, theta=None, _stack=()):
        """Yield (theta, proof_tree). proof_tree = (fact, rule_name_or_'fact', [subproofs])."""
        theta = {} if theta is None else theta
        g = subst(theta, goal)
        if g in _stack: return                       # cycle (e.g. Reachable recursion)
        ground = not _vars(g)
        if ground:
            if g in self.facts:
                yield theta, (g, "fact", []); return   # one proof is enough for a ground fact
        else:
            for f in self._candidates(g):
                t2 = unify(g, f, theta)
                if t2 is not None: yield t2, (f, "fact", [])
        for r in self.rules:
            r = _standardize(r)
            t2 = unify(r.head, g, theta)
            if t2 is None: continue
            for t3, subs in self._bc_and(r.body, t2, _stack + (g,)):
                yield t3, (subst(t3, g), r.name, subs)
                if ground: return

    def _bc_and(self, goals, theta, stack):
        if not goals: yield theta, []; return
        for t1, p1 in self.backward_chain(goals[0], theta, stack):
            for t2, ps in self._bc_and(goals[1:], t1, stack):
                yield t2, [p1] + ps

    def prove(self, goal):
        """First proof of goal or None."""
        return next(self.backward_chain(goal), None)

def proof_str(proof, skip=("Adjacent", "Within2")):
    """Compact one-line rendering of a proof tree (geometry facts omitted)."""
    f, how, subs = proof
    if how == "fact": return fmt(f)
    inner = [proof_str(s, skip) for s in subs if s[0][0] not in skip]
    return f"{fmt(f)} by {how.split()[0]}[{', '.join(inner)}]"

if __name__ == "__main__":
    kb = FOLKB()
    kb.tell_percept((1, 1), False, "NONE"); kb.tell_percept((1, 2), False, "WEAK"); kb.tell_percept((2, 2), True, "STRONG")
    for g in [("Safe", (1, 3)), ("Safe", (3, 2)), ("Reachable", (1, 3))]:
        r = kb.prove(g); print(fmt(g), "->", proof_str(r[1]) if r else "NOT PROVED")
    kb.add_fact(("FileAt", (1, 3)))
    r = kb.prove(("Retrievable",)); print("Retrievable ->", proof_str(r[1]) if r else "NOT PROVED")
    print("forward-chained new facts:", len(kb.forward_chain()))
