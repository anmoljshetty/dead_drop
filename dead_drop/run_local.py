"""python run_local.py [mock|real] - run agent on one map; trace.log is written."""
import sys
from agent import run
if len(sys.argv) > 1 and sys.argv[1] == "real":
    from sim import Sim      # organiser-supplied sim.py in project root
    sim = Sim()              # TODO: adapt to the kit's constructor / map selection
else:
    from tools.mock_sim import MockSim
    sim = MockSim(mines={(3,4),(5,2),(6,6)}, file=(4,7))
print(run(sim))
