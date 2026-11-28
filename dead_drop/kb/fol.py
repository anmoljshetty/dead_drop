"""LEVEL 2 - First-order Horn clauses, unification, forward + backward chaining. OWN code.
Facts as tuples: ("Visited",(3,4)), ("NoTremor",(3,4)), ("Adjacent",x,y) ...
Variables: strings starting with '?'.
Rules:
  Safe(x)       <= Adjacent(x,y) & Visited(y) & NoTremor(y)
  Eliminated(x) <= Visited(y) & NoSignal(y) & Within2(x,y)
"""
def is_var(t): return isinstance(t, str) and t.startswith("?")

def unify(x, y, theta):
    """TODO: return substitution dict or None. Handle vars, tuples, occurs-check optional."""
    raise NotImplementedError

def subst(theta, t):
    raise NotImplementedError

class Rule:
    def __init__(self, head, body): self.head, self.body = head, body

class FOLKB:
    def __init__(self): self.facts, self.rules = set(), []
    def add_fact(self, f): self.facts.add(f)
    def forward_chain(self):
        """TODO: apply rules to fixpoint; return newly derived facts."""
        raise NotImplementedError
    def backward_chain(self, goal, theta=None):
        """TODO: yield (theta, proof_tree) for goal e.g. ("Safe",(3,4)) / ("Retrievable",)."""
        raise NotImplementedError
