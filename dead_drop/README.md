# Operation Dead Drop - Team ____
## Run
pip install -r requirements.txt; copy sim.py + CSVs (data/) ; `python run_local.py real`
## Environment (PEAS)
- Performance measure: (+25 extract, +8 alive, efficiency; -50 mine, -30 no file, -1 detour)
- Environment: 8x8 grid, hidden 3-5 mines + 1 file
- Actuators: MOVE N/E/S/W, EXTRACT
- Sensors: tremor, signal (STRONG/WEAK/NONE), pos, last_result
- Properties: partially observable / deterministic / static / discrete (justify each)
## Roles
Logic pair: ____ , ____   |  ML pair: ____ , ____
## Files
agent.py, kb/ (prop, fol, resolution), intel/, trace.log (Map B), ml_report.md
## UI (mission replay + "how it works")
`python tools/export_replay.py [N]` runs the agent on the demo maps (+N random ones) and writes `ui/replay.js`.
Then open `ui/index.html` in a browser (no server): step through a mission on the 8x8 grid with the
P(mine) heatmap, proven safe cells/mines, file candidates and the TELL/ASK/PROOF trace for each step.
`ui/how.html` explains the agent: PEAS, propositional KB + DPLL, FOL chaining, resolution, calculated risk, ML intel.
## Tests
`python tools/stress_test.py [N]` - N random mock maps; prints deaths / extracted / stuck.
