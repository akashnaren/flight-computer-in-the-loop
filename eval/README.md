# Eval

`eval/official_esa/` is the ESA-ADB scorer, copied unchanged. `eval/scoring.py` calls it in combined and anomalies-only modes and counts rare-nominal events that received an alarm. `eval/contract.py` checks that score files are headerless binary columns.
