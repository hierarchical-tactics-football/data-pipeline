# Data pipeline: soccer trajectory forecasting (CSC413)

This folder turns the open DFL and Metrica tracking data into 8 s windows (4 s observed, 4 s forecast, 5 Hz) and gives the rest of the team a fixed loader interface, as planned for Week 1 in the proposal (Section 3, steps 1–6).

| File | What it does |
|---|---|
| `preprocess.py` | Raw data → one `.npz` per match + `meta.json` (version 1 in `processed/`; `--version 2` and `3` in `../../dataset-expansion/v2`, `v3`). Needs kloppy; run once. |
| `soccer_dataset.py` | `SoccerWindows` dataset, `make_loader`, `carry_over_batches`, `edge_features`. Needs only NumPy (+ PyTorch for tensors). |
| `check_data.py` | Re-derives the proposal's EDA numbers from `processed/` and tests the loader. |
| output | One `.npz` per match (about 5 MB each), `meta.json`, `matches.json`. The `.npz` files are not in git: build them with `preprocess.py`. |

## Quick start

Model code only needs `processed/` and `soccer_dataset.py`:

```python
from soccer_dataset import SoccerWindows, make_loader

train = SoccerWindows("processed", "train", augment=True)   # y -> -y with p = 0.5
val   = SoccerWindows("processed", "val")
loader = make_loader(train, batch_size=64, shuffle=True)
for batch in loader:
    x, mask = batch["x_obs"], batch["mask_obs"]             # (B, 20, 23, 9), (B, 20, 23)
    target, tmask = batch["y_fut"], batch["mask_fut"]       # (B, 20, 23, 2) metres, (B, 20, 23)
    ...
```

To rebuild `processed/` from scratch (about 1 min per match):

```bash
pip install -r requirements.txt
python preprocess.py                            # downloads with kloppy
python preprocess.py --raw-dir ~/kloppy_cache   # or reuse files kloppy already downloaded
python check_data.py --processed processed       # interface checks and summary statistics
```

## Splits

Neighbouring windows overlap, so splits are by match. They're set in `SPLITS` in `preprocess.py` and copied into `meta.json`.

| Split | Matches | Windows | Transitions |
|---|---|---:|---:|
| train | 1. FC Köln – FC Bayern München (`dfl_J03WMX`); Fortuna Düsseldorf – SSV Jahn Regensburg (`dfl_J03WOH`); Fortuna Düsseldorf – F.C. Hansa Rostock (`dfl_J03WOY`); Fortuna Düsseldorf – 1. FC Nürnberg (`dfl_J03WPY`); Fortuna Düsseldorf – FC St. Pauli (`dfl_J03WQQ`) | 12,427 | 4,425 (36%) |
| val | VfL Bochum 1848 – Bayer 04 Leverkusen (`dfl_J03WN1`) | 2,022 | 944 (47%) |
| test | Fortuna Düsseldorf – 1. FC Kaiserslautern (`dfl_J03WR9`) | 2,783 | 791 (28%) |
| metrica | Metrica sample games 1–3 (`metrica_1`–`metrica_3`), cross-dataset test only | 7,766 | 1,657 (21%) |

The two Bundesliga 1 matches go to different splits (Köln–Bayern in train, Bochum–Leverkusen in validation); the five 2. Bundesliga matches are all Düsseldorf home games, and one of them (against Kaiserslautern) is the test match. Normalization statistics come from the training matches only.

## What one item contains

`SoccerWindows[i]` returns a dict of tensors (`get_numpy(i)` returns the same as NumPy arrays). Batched with `B` windows and `N = 23` agents:

| Key | Shape, type | Meaning |
|---|---|---|
| `x_obs` | (B, 20, N, 9) float | Node features, normalized: x/52.5, y/34, vx/10, vy/10, (x − x_ball)/52.5, (y − y_ball)/34, then standardized minutes on the pitch, distance covered and high-speed running (zero for the ball). |
| `mask_obs` | (B, 20, N) bool | Agent tracked at that observed step. Untracked agents have all-zero features. |
| `obs_pos` | (B, 20, N, 2) float | Observed positions in metres (same frame as the targets). |
| `y_fut` | (B, 20, N, 2) float | **Target:** the next 4 s of positions in metres. |
| `mask_fut` | (B, 20, N) bool | Target exists; multiply the loss by it. |
| `last_pos` | (B, N, 2) float | Last observed position; the decoder adds its cumulative displacements to this. |
| `agent_type` | (B, N) long | 0 in possession, 1 out of possession, 2 ball. |
| `team` | (B, N) long | 0 home, 1 away, 2 ball. |
| `role` | (B, N) long | 0 unknown, 1 goalkeeper, 2 defender, 3 midfielder, 4 forward (ball 0). |
| `context` | (B, 3) float | Standardized match minute, goal difference for the team in possession, seconds since possession last changed. |
| `last_event` | (B,) long | Type of the last on-ball event: `none, pass, set_piece, shot, duel, recovery, ball_out, foul, other`. |
| `last_event_by` | (B,) long | 0 unknown, 1 team in possession, 2 the other team. |
| `is_transition` | (B,) bool | Phase label: possession changes between 1 s before the forecast and its end. |
| `flipped`, `flipped_y` | (B,) bool | Window rotated so possession attacks +x; y-reflection applied. |
| `match`, `seq`, `k`, `window` | (B,) long | Match index, carry-over sequence id, window number in the sequence, dataset index. |

**Slots.** Agents always sit in the same 23 slots: 0–10 home players, 11–21 away players, 22 the ball. Within a team, the goalkeeper comes first, then players by role and shirt number. Slots are fixed for a whole ball-in-play sequence (no substitutions happen while the ball is in play), so a carried-over per-agent state stays with the same player. Possession is given by `agent_type`, not by slot order. The model is permutation-equivariant, so slot order is not a feature.

**Coordinates.** Pitch-centred metres. Each window is rotated by 180° when needed so the team in possession attacks +x. The proposal says "mirror"; a rotation keeps a left winger on the left, and the y-reflection augmentation covers the other symmetry. `SoccerWindows(..., mirror=False)` keeps the home team attacking +x instead.

**Edge features.** `edge_features(pos, team, mask)` returns (…, N, N, 4) tensors with dx, dy, distance and same team for every pair, zeroed for missing agents.

## Carry-over (HRM-Agent variant)

`carry_over_batches` keeps each sequence's windows in time order. Each batch element is a lane that plays whole sequences back to back, and step t+1 of a lane is the window 1 s after step t:

```python
from soccer_dataset import carry_over_batches

for batch, reset, active in carry_over_batches(train, batch_size=64, seed=epoch):
    z = torch.where(reset[:, None, None], model.initial_state(batch), z)  # new sequence: reset state
    pred, z = model(batch, z)
    m = batch["mask_fut"] & active[:, None, None]                          # finished lanes: no loss
    loss = ((pred - batch["y_fut"]).norm(dim=-1) * m).sum() / m.sum()
    z = z.detach()
```

A sequence is a run of consecutive valid windows inside one ball-in-play period. It ends at a stoppage, and also wherever the ball is briefly untracked, because those windows are dropped. One thing to decide when building carry-over: the per-window rotation flips the frame when possession changes mid-sequence (`flipped` tells you when). If that hurts the carried state, use `mirror=False` for the carry-over runs.

## Data summary

| Key | Match | Ball-in-play frames | Windows | Transitions | Sequences | Score | Event shift (s), 1st / 2nd half |
|---|---|---:|---:|---:|---:|---|---|
| `dfl_J03WMX` | 1. FC Köln – FC Bayern München | 85,369 | 2,704 | 989 | 80 | 1–2 | -1.04 / -0.68 |
| `dfl_J03WN1` | VfL Bochum 1848 – Bayer 04 Leverkusen | 68,377 | 2,022 | 944 | 80 | 3–0 | +0.52 / +0.28 |
| `dfl_J03WOH` | Fortuna Düsseldorf – SSV Jahn Regensburg | 71,945 | 2,185 | 847 | 78 | 4–0 | -0.24 / +1.20 |
| `dfl_J03WOY` | Fortuna Düsseldorf – F.C. Hansa Rostock | 76,286 | 2,284 | 864 | 87 | 3–1 | +0.80 / +0.20 |
| `dfl_J03WPY` | Fortuna Düsseldorf – 1. FC Nürnberg | 81,460 | 2,575 | 845 | 79 | 0–1 | -0.64 / -1.12 |
| `dfl_J03WQQ` | Fortuna Düsseldorf – FC St. Pauli | 84,352 | 2,679 | 880 | 80 | 1–0 | +0.24 / -0.28 |
| `dfl_J03WR9` | Fortuna Düsseldorf – 1. FC Kaiserslautern | 85,316 | 2,783 | 791 | 74 | 1–2 | +0.20 / -1.20 |
| `metrica_1` | Metrica game 1 | 88,251 | 2,559 | 583 | 107 | 3–0 | none needed |
| `metrica_2` | Metrica game 2 | 83,272 | 2,322 | 458 | 110 | 3–2 | none needed |
| `metrica_3` | Metrica game 3 | 97,436 | 2,885 | 616 | 109 | 0–2 | none needed |

All counts match the proposal's EDA (`eda_stats.json`) exactly, and so do the constant-velocity errors (players 0.86 / 2.54 / 7.17 m at 1 / 2 / 4 s on DFL, ball 28.9 m at 4 s; Metrica players 6.31 m at 4 s).

## Decisions beyond the proposal

The proposal leaves these details open, so they are written down here. Change them in `preprocess.py` if the team disagrees.

1. **Event timing (DFL).** DFL event timestamps are off from the tracking clock by up to 1.2 s in either direction, and the offset changes from half to half (the shifts found range from -1.20 to +1.20 s). For each half, the script finds the shift that puts the passer closest to the ball at the moment of each pass, then applies it to all events. The shift and the resulting median passer–ball distance are in `matches.json`. Metrica events carry tracking frame numbers, so they need no shift.
2. **Metrica possession and phase labels.** Metrica tracking has no possession flag, so possession comes from the event log: it is the team of the latest pass, set piece, shot, recovery, carry or ball loss. Metrica windows therefore get transition labels too; the EDA had none for them.
3. **Roles.** DFL roles come from the position codes in DFL's match information file (`TW` goalkeeper; `IV*`, `LV`, `RV` defenders; `DM*`, `H*`, `LM`, `RM`, `ZO`, `OLM`, `ORM` midfielders; `ST*`, `LA`, `RA` forwards), read directly because kloppy leaves some codes unmapped; a substitute without a listed position takes the role of the player he replaced. Metrica gives no positions, so only goalkeepers are known, inferred in each half as the player furthest from his team's mean x among those on the pitch for at least half of it. For the cross-dataset test, use `role_mode="gk_only"`; for a model you will test on Metrica, train with it as well.
4. **Physical load.** Minutes on the pitch are time actually tracked. Distance is summed at 25 Hz. High-speed running is distance covered above 5.5 m/s (19.8 km/h). All three are cumulative from kick-off and never reported per player (Ethics section).
5. **Last on-ball event.** The vocabulary is shared by both providers. Metrica game 3 also logs carries, which the other matches lack, so carries are skipped there (they still count for possession). A duel is credited to the team that won it (DFL's `WinnerTeam`; Metrica's WON/LOST subtype).
6. **Score.** Goals are counted from shot outcomes, with own goals credited to the other team. The final scores match the DFL match metadata.
7. **Metrica pitch size.** Metrica doesn't publish pitch dimensions, so 105 × 68 m is assumed, as in the EDA.
8. **Windows.** A window needs the ball tracked in all 40 steps (the same rule as the EDA). Players missing from some steps are masked, not dropped.
9. **Velocities.** In version 1, following step 2 of the proposal, velocities are central differences at 25 Hz computed inside each ball-in-play sequence, so they never cross a stoppage (the ball is often moved for a restart). A frame-to-frame jump faster than 12.5 m/s for a player or 50 m/s for the ball is treated as a tracking glitch: that velocity falls back to the clean neighbouring step, and the jump doesn't count towards distance covered. Positions themselves are left untouched. Central differences use the position 40 ms after the last observed step, a small leak of the future into the inputs, so versions 2 and 3 use a backward difference over the past 80 ms (25 Hz) or 100 ms (10 Hz) instead.
