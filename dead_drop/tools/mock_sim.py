"""Tiny stand-in for sim.py (same percept dict) so you can test BEFORE the kit arrives."""
from grid import *
class MockSim:
    def __init__(self, mines, file, actions=100):
        self.mines, self.file, self.left = set(mines), file, actions
        self.pos, self.has, self.over, self.alive = MP, False, False, True
    def _p(self, res):
        d = 99 if self.has else manhattan(self.pos, self.file)
        return dict(pos=self.pos, tremor=any(n in self.mines for n in neighbours(self.pos)),
                    signal="STRONG" if d == 1 else "WEAK" if d == 2 else "NONE",
                    last_result=res, agent_alive=self.alive, has_file=self.has,
                    actions_left=self.left, mission_over=self.over)
    def reset(self): return self._p("START")
    def step(self, a):
        self.left -= 1; res = "OK"
        if a[0] == "EXTRACT":
            if self.pos != MP: res = "NOT_AT_MP"
            elif not self.has: res = "NO_FILE"
            else: res, self.over = "EXTRACTED", True
        elif a[0] == "MOVE" and a[1] in DIRS:
            n = (self.pos[0]+DIRS[a[1]][0], self.pos[1]+DIRS[a[1]][1])
            if not in_grid(n): res = "BLOCKED"
            else:
                self.pos = n
                if n in self.mines: res, self.alive, self.over = "MINE", False, True
                elif n == self.file and not self.has: res, self.has = "FOUND_FILE", True
        else: res = "BAD_ACTION"
        if self.left <= 0: self.over = True
        return self._p(res)
