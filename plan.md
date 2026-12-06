# Data pipeline: status and plan

Tracks the exploratory data analysis (EDA) and preprocessing for the proposal ([proposal/proposal.tex](proposal/proposal.tex), Section 3) and hands off to model work (GNN encoder, then HRM). For how to use the code, see [CLAUDE.md](CLAUDE.md) and the [dfl_metrica README](exploratory-data-analysis/dfl_metrica/README.md).

**Status (2026-11-12):** the Week 1 data work is done. `check_data.py --processed .` ends with *All checks passed*. The only open items are housekeeping (Section 4). The next step is the graph encoder (Section 6).

## 1. Sources in use

| | DFL ([Bassek et al., 2025](https://huggingface.co/datasets/pysport/idsse-data)) | Metrica ([sample-data](https://github.com/metrica-sports/sample-data)) |
|---|---|---|
| Matches | 7 (2 Bundesliga, 5 2. Bundesliga, 2022/23) | 3 (anonymized) |
| Rate, agents | 25 Hz → 5 Hz, 22 players + ball | 25 Hz → 5 Hz, 22 players + ball |
| Events | Yes (offset by up to ±1.2 s; corrected per half) | Yes (with frame numbers; no correction needed) |
| Possession | Per-frame flag | Derived from events |
| Roles | Position codes → GK/DEF/MID/FWD | Goalkeeper inferred only |
| Ball-in-play frames | 553,105 (6.1 h) | 268,959 (3.0 h) |
| Windows (8 s, 1 s stride) | 17,232, of which 6,160 (36%) are transitions | 7,766, of which 1,657 (21%) are transitions |
| Role | Train / val / test | Cross-dataset test only |

**Splits (by match):**

| Split | Windows | Share of transitions | Sequences |
|---|---:|---:|---:|
| train (5 matches) | 12,427 | 36% | 404 |
| val (J03WN1) | 2,022 | 47% | 80 |
| test (J03WR9) | 2,783 | 28% | 74 |
| metrica (3 matches) | 7,766 | 21% | 326 |

Per-match counts, scores and event offsets are in [matches.json](exploratory-data-analysis/dfl_metrica/matches.json).

## 2. EDA findings
- **Speeds:** players have a median of 2.1 m/s (95th percentile 5.3). The ball has a median of 6.2 m/s with a long tail beyond 18.9 m/s. Report player and ball errors separately.
- **Phase balance:** 36% of DFL windows are transitions, ranging from 28% to 47% per match. Any single test match has 791–989 transition windows.
- **Constant-velocity baseline (B2)** uses the velocity over the last 0.4 s:

  | | 1 s | 2 s | 4 s | Ball at 4 s |
  |---|---:|---:|---:|---:|
  | DFL players | 0.86 m | 2.54 m | 7.17 m | 28.9 m |
  | Metrica players | 0.71 m | 2.17 m | 6.31 m | 26.8 m |

  The error roughly triples when the horizon doubles from 2 s to 4 s. Metrica errors are slightly lower, a modest shift between providers.
- **Data quality:** 99.7% of player-steps are tracked. The ball is tracked in every window frame by construction. After glitch removal, maximum speeds are 12.5 m/s for players and 47.9 m/s for the ball. Final scores match the metadata wherever metadata exists.
- **Difficulties:** there are only 7 training-domain matches, so overfitting is a risk. The future 4 s ahead is multimodal. Transition and settled windows are imbalanced.

## 3. Proposal Section 3 checklist

| Step | Status | Where / notes |
|---|---|---|
| 1. Pitch-centred metres, attack +x | ✅ | `preprocess.py` (home attacks +x), `SoccerWindows` (rotation per window). Implemented as a **180° rotation**, not a mirror, so wings stay on their side. |
| 2. Ball-in-play filter, central-difference velocities, 5 Hz | ✅ | Velocities are computed within each sequence. Jumps above 12.5 / 50 m/s fall back to the clean neighbouring step. |
| 3. 40-step windows, 1 s stride, within a half, masks | ✅ | Windows need the ball tracked in all 40 steps. Missing players are masked. |
| 4. Context: minute, goal difference, time since possession change, load | ✅ | DFL events are shifted per half (passer-closest-to-ball fit). |
| 5. Transition / settled labels | ✅ | Also derived for Metrica, from events. This is not in proposal Table 1. |
| 6. Normalization | ✅ | Statistics come from the training matches only (`meta.json`). |
| Split by match + y-reflection augmentation | ✅ | `SPLITS` in `preprocess.py`; `augment=True`. |
| Table 2: tactical labels (clustered formations) | ⬜ stretch | Not started. The formation field in the data is empty. |

All other decisions beyond the proposal are listed in the [dfl_metrica README](exploratory-data-analysis/dfl_metrica/README.md#decisions-beyond-the-proposal).

## 4. Open items (housekeeping)
- [ ] **Path mismatch.** The `.npz` files and JSONs sit in `exploratory-data-analysis/dfl_metrica/`, but the README, `SoccerWindows(root="processed")` and `check_data.py` default to `processed/`. Either move them into `dfl_metrica/processed/` or change the defaults and the README.
- [ ] **Missing EDA artefacts.** `eda.py`, `eda_stats.json` and `figures/eda.pdf` (proposal Fig. 1) are referenced but not in the repo. Without `eda_stats.json`, `check_data.py` silently skips its EDA-equality checks. Recover them from whoever produced the proposal figure and commit them, for example to `exploratory-data-analysis/dfl_metrica/eda/`.
- [ ] **Commit the move of `proposal.pdf` into `proposal/`.** It is currently an uncommitted deletion plus a new folder.
- [ ] Fill in the root [README.md](README.md), which is currently just a title. It can point to `CLAUDE.md` and `plan.md`.
- [ ] Optional: a transition-weighted sampler for training. `SoccerWindows.is_transition()` already returns the labels.
- [ ] Optional: a data card for the `.npz` files (about 50 MB in git). Consider Git LFS if more data is added.

## 5. Other potential sources (not adopted)
These are candidates for a stretch goal or an extra test set only. The details are unverified, so check them before use. **Recommendation:** stay with DFL + Metrica for the course timeline. Both are already processed, validated and permissively available.

| Source | What it offers | Fit |
|---|---|---|
| PFF FC FIFA World Cup 2022 | Broadcast-derived tracking and events for every match. Free, but requires registration. | Large and international. A new loader and licence review would be needed, so it is too much for Weeks 2–5. |
| SkillCorner open data | Broadcast tracking at about 10 Hz for a handful of matches. Off-camera players are missing or extrapolated. | Needs heavy masking and has a different rate. Only usable as a robustness test. |
| StatsBomb 360 | Events with freeze frames of visible players at each event. | No continuous tracking, so it is **unsuitable** for forecasting. |

## 6. Hand-off to the GNN (Week 2)
What the graph encoder (proposal Section 4, "Graph encoder") gets from the loader:
- **Nodes per observed step t:** `x_obs[:, t]` (9 features) plus learned embeddings of `agent_type` (3 values) and `role` (5 values). Missing agents have all-zero features and `mask_obs = False`. Mask them out of attention or messages, rather than relying on the zeros.
- **Edges:** fully connected, `edge_features(obs_pos[:, t], team, mask_obs[:, t])` → `(B, 23, 23, 4)`. `obs_pos` is in metres, so scale it (for example `/ (52.5, 34)` for dx, dy and `/ 52.5` for the distance) before the message MLP.
- **Time:** a GRU shared across agents runs over the 20 steps. The final hidden state is the agent representation (d = 128).
- **First target, B3** (graph encoder + MLP decoder, no HRM core): the decoder outputs 20 displacements per agent, and their cumulative sum is added to `last_pos`. The loss is ADE in metres masked by `mask_fut`. Report ADE and FDE at 1–4 s for players vs ball and transition vs settled, and compare against the B2 numbers above.
- **Metrica evaluation:** train any model that will be tested on Metrica with `role_mode="gk_only"`.
- **Carry-over (Jaejo):** use `carry_over_batches`. Rotation per window flips the frame when possession changes (`flipped`). Use `mirror=False` if that hurts the carried state.
- **Where model code goes:** `../tactical-models/` (currently empty). Import the loader from here rather than copying it.

## 7. Changelog
- **2026-12-06:** Dataset expansion started: [dataset-expansion/plan.md](dataset-expansion/plan.md). `preprocess.py --version 2` (past-only velocities + 20 SkillCorner matches, about 41k windows); version 1 is unchanged. DFL/Metrica v2 rebuild and the learning curve are still to do.
- **2026-11-12:** Pipeline (`preprocess.py`, `soccer_dataset.py`, `check_data.py`) and the processed data for all 10 matches are committed. `check_data.py --processed .` passes. Added `CLAUDE.md` and this `plan.md`.
