# tech-note-1 — Effective Independence

Companion code for the technical note **“Effective Independence”**
([note-en.html](note-en.html) in this repo): panels of language models carry
fewer independent votes than the literature reports, because the effective
number of votes is computed from the φ coefficient where the latent model
implies the tetrachoric correlation.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23133109.svg)](https://doi.org/10.5281/zenodo.23133109) — archived release v1.0. The note itself: [doi:10.5281/zenodo.23132592](https://doi.org/10.5281/zenodo.23132592).

Two kinds of measurement live here:

- **Synthetic worlds** (`versions/v001`, `v002`) — the latent error
  correlation is known by construction, so the estimators themselves
  (φ vs tetrachoric) are validated against a known truth before any
  real-model data is touched.
- **Real model pools** (`versions/v003`, `v004`) — per-instance correctness
  for 24–28 open models from the archived Open LLM Leaderboard (v1, ungated,
  no token needed), zero inference cost. Both estimators recomputed pairwise
  from the actual 2×2 tables.

## Run

```
pip install -r requirements.txt   # numpy only (+pytest for tests)
python3 run.py --list             # available versions
python3 run.py v001               # synthetic world, no downloads
python3 run.py v003               # real pools (downloads ~20 MB of per-instance data on first run)
python3 run.py --verify           # re-run all versions against recorded snapshots
python3 -m pytest tests/ -q       # estimator recovery on known truth
```

Data source details (which leaderboard dataset is ungated, column quirks,
alignment traps): [DATA.md](DATA.md). Per-model per-item correctness is
cached under `.cache/` after the first download.

The tetrachoric implementation (`core/stats.py`) is self-contained: the
bivariate normal CDF is integrated numerically and the inverse normal uses
Acklam's approximation — no dependencies beyond numpy, every step auditable.

Each version directory keeps its own `README.md` (what it measures) and
`RESULTS.md` (findings journal; some entries in Russian — this began as a
personal research log).
