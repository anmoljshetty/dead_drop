"""python run_local.py [mock | real [map_A|map_B|...]]  - run the agent on one map; writes trace.log.
`real` uses the organisers' sim.py with a kit map (default map_B, the trace.log deliverable).
For the kit's own runner with a picture of the sector:  python run_practice.py map_B --trace"""
import sys
from agent import run
if len(sys.argv) > 1 and sys.argv[1] == "real":
    from sim import Sim
    sim = Sim.practice(sys.argv[2] if len(sys.argv) > 2 else "map_B")
    run(sim)
    print(sim.summary())
else:
    from tools.mock_sim import MockSim
    print(run(MockSim(mines={(3, 4), (5, 2), (6, 6)}, file=(4, 7))))
