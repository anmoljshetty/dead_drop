"""LEVEL 1 - propositional KB with OWN inference (unit propagation + DPLL model checking).
Symbols: ("Mine", cell) and ("File", cell). A literal is (symbol_name, cell, sign).
Percept rules encoded:
  Tremor_c  <=> OR(Mine_n for n in neighbours(c))   (no tremor -> each neighbour clear)
  STRONG at c : File at distance exactly 1 ; WEAK : exactly 2 ; NONE : none within 2 (if not carrying)
  Exactly one File, never Mine and File in same cell, MP+(1,2)+(2,1) have no mine.
"""
from grid import *

def L(name, cell, sign=True): return (name, cell, sign)
def neg(l): return (l[0], l[1], not l[2])

class PropKB:
    def __init__(self):
        self.clauses = []
        self._seen = set()
        self.visited = set()
        self.tremor_cells = set()
        self.file_known = None   # cell where we picked the file up
        self.told = []           # human readable TELL log for trace
        for c in ALWAYS_CLEAR: self._add([L("Mine", c, False)], f"always clear {c}")
        cells = all_cells()
        self._add([L("File", c) for c in cells], "at least one File")
        for i, a in enumerate(cells):                  # at most one File
            for b in cells[i+1:]:
                self._add([L("File", a, False), L("File", b, False)])
        for c in cells:                                # no cell holds both
            self._add([L("Mine", c, False), L("File", c, False)])
        self._cache = None
        self._memo = {}

    def _add(self, lits, why=""):
        cl = frozenset(lits)
        if cl not in self._seen:
            self._seen.add(cl)
            self.clauses.append(cl)
            self._cache = None
            self._memo = {}          # every derived answer depends on the clause set
        if why: self.told.append(why)

    def tell(self, pos, tremor, signal, has_file):
        self.told = []
        self.visited.add(pos)
        if tremor: self.tremor_cells.add(pos)
        self._add([L("Mine", pos, False)], f"Mine{pos} false (alive here)")
        if has_file and self.file_known is None:
            self.file_known = pos
            self._add([L("File", pos)], f"File{pos} true (picked up)")
        if tremor:
            self._add([L("Mine", n) for n in neighbours(pos)], f"Tremor{pos}: OR Mine in {neighbours(pos)}")
        else:
            for n in neighbours(pos): self._add([L("Mine", n, False)], f"NoTremor{pos} -> Mine{n} false")
        if not has_file and self.file_known is None:
            want = {"STRONG": 1, "WEAK": 2}.get(signal)
            if want is not None:
                self._add([L("File", c) for c in all_cells() if manhattan(c, pos) == want], f"{signal}{pos}: File at dist {want}")
                for c in all_cells():
                    if manhattan(c, pos) != want: self._add([L("File", c, False)], f"{signal}{pos} -> File{c} false")
            else:
                for c in within(pos, 2): self._add([L("File", c, False)], f"NONE{pos} -> File{c} false")

    # ---- own inference: unit propagation + DPLL model checking ----
    def _propagate_clauses(self, clauses, init_val=None):
        val = dict(init_val) if init_val else {}
        changed = True
        while changed:
            changed = False
            for cl in clauses:
                open_lits, sat = [], False
                for (n, c, s) in cl:
                    v = val.get((n, c))
                    if v is None: open_lits.append((n, c, s))
                    elif v == s: sat = True; break
                if sat: continue
                if not open_lits: return None
                if len(open_lits) == 1:
                    n, c, s = open_lits[0]; val[(n, c)] = s; changed = True
        return val

    def propagate(self):
        if self._cache is not None: return self._cache
        val = self._propagate_clauses(self.clauses)
        if val is None: raise ValueError("Contradiction in KB")
        self._cache = val
        return val

    def _dpll(self, clauses, val):
        val = self._propagate_clauses(clauses, val)
        if val is None: return False
        # Find shortest unsatisfied clause
        best_open = None
        for cl in clauses:
            open_lits, sat = [], False
            for (n, c, s) in cl:
                v = val.get((n, c))
                if v is None: open_lits.append((n, c, s))
                elif v == s: sat = True; break
            if not sat:
                if best_open is None or len(open_lits) < len(best_open):
                    best_open = open_lits
                    if len(best_open) <= 2: break
        if best_open is None: return True
        var = (best_open[0][0], best_open[0][1])
        for sign in (True, False):
            nxt = dict(val); nxt[var] = sign
            if self._dpll(clauses, nxt): return True
        return False

    def _active(self, name, base):
        """Clauses about symbol `name` only, not yet satisfied by unit propagation (cached).
        Dropping the other clauses gives a WEAKER KB, so anything it entails the full KB
        entails too: the shortcut is sound (it may only miss a few rare proofs)."""
        k = ("active", name)
        if k not in self._memo:
            self._memo[k] = [cl for cl in self.clauses
                             if all(n == name for (n, _, _) in cl)
                             and not any(base.get((n, c)) == s for (n, c, s) in cl)]
        return self._memo[k]

    def entails(self, literal):
        """Return True iff KB |= literal: DPLL model checking shows KB & ~literal is unsatisfiable."""
        base = self.propagate()
        sym = (literal[0], literal[1])
        if sym in base: return base[sym] == literal[2]
        active = self._active(literal[0], base) + [frozenset([literal[0:2] + (not literal[2],)])]
        return not self._dpll(active, base)

    def _frontier_cells(self, base):
        f = set()
        for t in self.tremor_cells:
            for n in neighbours(t):
                if ("Mine", n) not in base: f.add(n)
        return f

    def proven_safe(self):
        if "safe" in self._memo: return set(self._memo["safe"])
        v = self.propagate()
        safe = {c for c in all_cells() if v.get(("Mine", c)) is False}
        for c in self._frontier_cells(v):
            if self.entails(L("Mine", c, False)): safe.add(c)
        self._memo["safe"] = safe
        return set(safe)

    def proven_mines(self):
        if "mines" in self._memo: return set(self._memo["mines"])
        v = self.propagate()
        mines = {c for c in all_cells() if v.get(("Mine", c)) is True}
        for c in self._frontier_cells(v):
            if self.entails(L("Mine", c, True)): mines.add(c)
        self._memo["mines"] = mines
        return set(mines)

    def file_candidates(self):
        """Cells that can still hold the file. Exactly one File exists, so the file cell must
        appear in EVERY positive File clause (each STRONG/WEAK reading), must not be ruled out
        by a unit clause, and cannot be a proven mine. Equivalent to asking
        entails(~File(c)) for each cell, but linear instead of one DPLL call per cell."""
        if self.file_known: return {self.file_known}
        if "cands" in self._memo: return set(self._memo["cands"])
        v = self.propagate()
        cands = {c for c in all_cells() if v.get(("File", c)) is not False}
        for cl in self.clauses:
            if cl and all(n == "File" and s for (n, _, s) in cl):
                cands &= {c for (_, c, _) in cl}
        cands -= self.proven_mines()
        self._memo["cands"] = cands
        return set(cands)

    def justify_safe(self, cell):
        """Short human-readable proof that cell is safe (for trace.log)."""
        if cell in ALWAYS_CLEAR: return "rule: MP and its neighbours are always clear"
        if cell in self.visited: return "already visited (agent survived)"
        nb = [n for n in neighbours(cell) if n in self.visited and n not in self.tremor_cells]
        if nb: return f"no tremor at visited neighbour(s) {nb}"
        v = self.propagate()
        if v.get(("Mine", cell)) is False: return "derived by unit propagation"
        return "derived by propositional model checking (entails)"

    def note_tremor(self, pos, tremor):
        if tremor: self.tremor_cells.add(pos)
