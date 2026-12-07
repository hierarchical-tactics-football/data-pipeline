# CLAUDE.md — data-pipeline

Data side of the CSC413 project *"Thinking Fast and Slow on the Pitch"*: a GNN + Hierarchical Reasoning Model (HRM) that, given 4 s of tracking data for 22 players + ball, forecasts the next 4 s. The proposal is [proposal/proposal.tex](proposal/proposal.tex) (PDF alongside). **Status, open items and the hand-off to model work live in [plan.md](plan.md)** — read it first and update it when you change something.

## Team (proposal Table 3)
- Yash — preprocessing, features, constant-velocity + LSTM baselines, docs
- Rayyan — graph encoder, graph-only baseline (B3), agent interaction, testing
- Inayah — HRM core, refinement, decoder, training
- Jaejo — carry-over, compute-matched baseline (B4), ablations, metrics

## Layout
```
data-pipeline/
  proposal/                         proposal.tex + proposal.pdf
  dataset-expansion/                data version 2: plan.md (status), licences.md, handoff.md, v2/ (processed data)
  raw/                              downloaded provider files (gitignored)
  exploratory-data-analysis/
    README.md                       intent: shared utils here, one folder per dataset
    dfl_metrica/                    the whole pipeline (README.md has the full spec)
      preprocess.py                 raw (kloppy) -> per-match .npz + meta.json + matches.json
      soccer_dataset.py             SoccerWindows, make_loader, carry_over_batches, edge_features
      check_data.py                 sanity checks; re-derives EDA numbers
      dfl_*.npz, metrica_*.npz      processed data (5 Hz, ball-in-play only)
      meta.json, matches.json       normalization stats/splits; per-match stats
../tactical-models/, ../research-evaluation/   sibling repos (currently empty READMEs)
```

## Loading data
Processed files sit **directly in `exploratory-data-analysis/dfl_metrica/`**, not in a `processed/` folder as the dfl_metrica README and the `root="processed"` default assume. Pass the root explicitly:

```python
import sys; sys.path.insert(0, "exploratory-data-analysis/dfl_metrica")
from soccer_dataset import SoccerWindows, make_loader, carry_over_batches, edge_features
root = "exploratory-data-analysis/dfl_metrica"
train = SoccerWindows(root, "train", augment=True)        # splits: train | val | test | metrica
metrica = SoccerWindows(root, "metrica", role_mode="gk_only")
```
- `augment=True` only for training (y -> -y, p = 0.5). `mirror=True` (default) rotates each window 180° so the team in possession attacks +x; `mirror=False` keeps home attacking +x (consider it for carry-over).
- `role_mode="gk_only"` for Metrica and for any model that will be evaluated on Metrica.

## Interface cheat-sheet (B = batch, N = 23)
- Slots: 0–10 home, 11–21 away, 22 ball; fixed within a ball-in-play sequence. Slot order is not a feature.
- `x_obs (B,20,N,9)` normalized node features `[x, y, vx, vy, x_rel_ball, y_rel_ball, minutes, distance, hsr]`; `mask_obs (B,20,N)`.
- `y_fut (B,20,N,2)` target **in metres**; `mask_fut`; `last_pos (B,N,2)` metres; `obs_pos (B,20,N,2)` metres.
- `agent_type (B,N)` 0 in poss / 1 out / 2 ball; `team`; `role` 0–4; `context (B,3)`; `last_event`, `last_event_by`; `is_transition`.
- `edge_features(pos, team, mask) -> (..., N, N, 4)` = `[dx, dy, dist, same_team]` in the units of `pos` (metres if you pass `obs_pos`).
- Full table: [exploratory-data-analysis/dfl_metrica/README.md](exploratory-data-analysis/dfl_metrica/README.md).

## Commands
```bash
cd exploratory-data-analysis/dfl_metrica
pip install -r requirements.txt                 # kloppy only needed for preprocess.py
python check_data.py --processed .              # must end with "All checks passed"
python preprocess.py --out . --only dfl_J03WMX --force   # rebuild one match (~1 min)
python preprocess.py --version 2 --raw-dir ../../raw    # version 2 -> dataset-expansion/v2 (v1 stays untouched)
```

## Invariants — do not break
- **Version 1 data (`dfl_metrica/*.npz`, `meta.json`) is frozen**: models trained on it must stay reproducible. New data goes in a new version folder (`dataset-expansion/v2/`), never over v1.
- Split **by match** only (windows overlap). Train: J03WMX, J03WOH, J03WOY, J03WPY, J03WQQ; val: J03WN1; test: J03WR9; Metrica = cross-dataset test only.
- Normalization stats come from training matches only (`meta.json["norm"]`).
- Targets and reported errors are in metres; model inputs are normalized.
- Mask losses with `mask_fut`; report player and ball errors separately, and transition vs settled.
- Ethics: never report physical-load/fatigue features per player; no player-identity features or rankings.
- After regenerating any `.npz`, rerun `check_data.py` and update [plan.md](plan.md).
