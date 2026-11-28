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
