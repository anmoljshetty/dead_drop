"""Run the agent on many random valid mock maps. Checks: never dies; reports extract rate."""
import os, random, sys
sys.path.insert(0, ".")
from grid import *
from agent import run
from tools.mock_sim import MockSim
def rand_map(rng):
    cells = [c for c in all_cells() if c not in ALWAYS_CLEAR]
    mines = set(rng.sample(cells, rng.randint(3, 5)))
    return mines, rng.choice([c for c in cells if c not in mines])
rng = random.Random(0); n = int(sys.argv[1]) if len(sys.argv) > 1 else 300; dead = ext = stuck = 0
for _ in range(n):
    m, f = rand_map(rng); p = run(MockSim(m, f), trace_path=os.devnull)
    dead += not p["agent_alive"]; ext += p["last_result"] == "EXTRACTED"
    stuck += p["agent_alive"] and p["last_result"] != "EXTRACTED"
print(f"maps={n} died={dead} extracted={ext} stuck(no safe move)={stuck}")
