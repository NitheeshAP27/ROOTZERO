# ROOTZERO — development starter
SNH-AI-01 / CausalTwin. This is a tested starter, not a finished submission.

## Windows PowerShell
Extract this folder, open it in Antigravity, then open a terminal at the extracted folder root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe demo.py
```
If Python 3.12 is unavailable, use `py -3.11` or another supported installed Python version. Running the venv Python directly avoids changing PowerShell execution policy. For Linux/macOS use `python3 -m venv .venv` then `.venv/bin/python -m pip install -r requirements.txt`, `.venv/bin/python -m pytest -q`, `.venv/bin/python demo.py`.

## Implemented
- Public observation/intervention contract; isolated simulator package; exact paired twin telemetry; fresh paired intervention episodes, treatment noise, four generator families (ordinary, twins, nonlinear, drift), multiple-active and empty controls.
- Conjugate Bayesian regression over 16 subsets, incremental posterior updates, Monte Carlo information gain / experiment cost, random and greedy experiment policies, budget accounting, posterior tempering primitive, JSON-compatible evidence log.
- 37 passing developer tests in the build environment; smoke demo on one development twin pair. Both MAP subsets matched this pair but both investigations remained uncertain at the stopping threshold. This is not a benchmark or a validated remediation.

## Not implemented yet
- Observation-informed prior (currently symmetric); rigorous observational baseline and held-out evaluation; dose-response risk prediction, confidence bounds and independent minimum-dose validation; automatic drift detection (only simulator change and posterior tempering primitives exist); graph/UI, benchmark charts, final submission. The Bayesian discovery output is a hypothesis, never an intervention recommendation. Nonlinear model mismatch handling is preliminary.
- The simulator adapter is a module boundary, not a security sandbox. The AST check catches direct forbidden imports, not deliberate Python introspection.

## Next implementation milestone
Read MASTER_SPEC.md. Add dose-response and validation before frontend. Use fresh independent `do()` batches; define risk as fraction of episodes whose mean latency exceeds 150 ms. Account for every experiment. Fit tested doses 0, .05, .10, .20; predict .07; validate separately. Do not claim a global minimum from interpolation. Implement and test abstention. Then benchmark observational regression and lagged ranking, random selection, greedy selection and exhaustive reference with separate development/test seeds. Freeze thresholds on development data only. Hold out nonlinear family. All metrics must be computed, never prefilled.

## Reproducibility / limitations
Smoke seed 7 is a development case; do not include it as final test evidence. Results apply only to synthetic mechanisms. The 16 subset hypotheses model individual control effects; they do not recover a complete directed network. Disclose AI-assisted development according to organizer rules. Verify exact submission cutoff.
