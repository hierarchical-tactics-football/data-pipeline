# data-pipeline

Data preparation for *Thinking Fast and Slow on the Pitch* (CSC413, University of Toronto): turning open soccer tracking data into 8 s windows, 4 s observed and 4 s to forecast, for 22 players and the ball. The models, training code and results are in the [tactical-models](https://github.com/hierarchical-tactics-football/tactical-models) repository.

**This repository holds the code, not the data.** The processed `.npz` files are built locally with `preprocess.py`, which downloads the raw data from each provider.

## Sources

| source | matches | tracking | licence |
|---|---:|---|---|
| [DFL / IDSSE](https://huggingface.co/datasets/pysport/idsse-data) ([Bassek et al., 2025](https://doi.org/10.1038/s41597-025-04505-y)) | 7: German Bundesliga 1 and 2, 2022/23 | in-stadium cameras, 25 Hz, synchronized events | CC-BY 4.0 |
| [Metrica Sports sample data](https://github.com/metrica-sports/sample-data) | 3, anonymized | 25 Hz, events | public sample release |
| [SkillCorner open data](https://github.com/SkillCorner/opendata) | 20: Australian A-League, 2024/25 | broadcast video, 10 Hz; off-camera players extrapolated and flagged | MIT |

All three are read with [kloppy](https://github.com/PySport/kloppy). Player names are never stored. The licence notes are in [dataset-expansion/licences.md](dataset-expansion/licences.md); credit SkillCorner when using its data.

## Data versions

| version | contents | built with | output folder |
|---|---|---|---|
| 1 | DFL + Metrica, 4 s history | `preprocess.py --out .` | `exploratory-data-analysis/dfl_metrica/` |
| **2** (used for the final models) | adds 18 SkillCorner matches to training; velocities from past positions only | `preprocess.py --version 2` | `dataset-expansion/v2/` |
| 3 | version 2 with 10 s of history instead of 4 s | `preprocess.py --version 3` | `dataset-expansion/v3/` |

Version 2 fixes a small leak in version 1: its velocities were central differences, so the last observed velocity used a position 40 ms into the forecast.

## Summary statistics

| | DFL | Metrica | SkillCorner |
|---|---:|---:|---:|
| ball-in-play frames | 553,105 (6.1 h) | 268,959 (3.0 h) | 639,039 (17.8 h) |
| windows | 17,232 | 7,766 | 40,811 |
| transitions | 36% (28–47% per match) | 21% | 29% |
| player positions measured | 99.7% | – | 64% (median per match) |
| constant-velocity player error at 1 / 2 / 4 s | 0.86 / 2.54 / 7.17 m | 0.71 / 2.17 / 6.31 m | 0.93 / 2.81 / 7.99 m |
| constant-velocity ball error at 4 s | 28.9 m | 26.8 m | – |

- **Speeds (DFL):** players move at a median of 2.1 m/s (95th percentile 5.3); the ball at 6.2 m/s, with a long tail beyond 18.9 m/s. Report player and ball errors separately.
- **Difficulty:** a constant-velocity forecast's error roughly triples when the horizon doubles from 2 to 4 s, as players decelerate, turn and react to each other. A *transition* (possession changes around the forecast) is harder than settled play for every model we trained.
- Per-match counts, scores and event offsets: [exploratory-data-analysis/dfl_metrica/README.md](exploratory-data-analysis/dfl_metrica/README.md#data-summary).

## Splits

Neighbouring windows overlap by up to 7 s, so we split **by match**: a random split would put near-copies of test windows in training. Normalization statistics come from the training matches only.

| split | version 1 | version 2 | windows (v2) | transitions |
|---|---|---|---:|---:|
| train | 5 DFL | 5 DFL + 18 SkillCorner | 49,410 | 30% |
| validation | 1 DFL (Bochum–Leverkusen) | same | 2,022 | 47% |
| test | 1 DFL (Düsseldorf–Kaiserslautern) | same | 2,783 | 28% |
| cross-dataset test | 3 Metrica | same | 7,766 | 21% |
| held out | – | 2 SkillCorner | 3,828 | – |

Validation and test stay on DFL, where almost every position is measured, so results across versions are comparable. Version 3 keeps the same matches. It has fewer windows (train 38,281, validation 1,597, test 2,361), because each window needs 14 s of uninterrupted play.

## Transformations

All in [preprocess.py](exploratory-data-analysis/dfl_metrica/preprocess.py), so they can be rerun exactly:
1. **Coordinates:** metres from the pitch centre. Each window is rotated by 180° when needed, so the team in possession attacks to the right.
2. **Filtering and resampling:** out-of-play frames dropped (DFL status flag; untracked ball for Metrica; SkillCorner's ball state), resampled to 5 Hz. Velocities are computed within each ball-in-play sequence, and frame-to-frame jumps above 12.5 m/s (players) or 50 m/s (ball) are treated as tracking glitches.
3. **Windows:** 40 steps (8 s; 70 steps in version 3), a new one every 1 s, kept only if the ball is tracked in every step. Missing players are masked. SkillCorner's extrapolated positions may be inputs but never targets.
4. **Features per agent:** position, velocity, position relative to the ball, minutes on the pitch, distance covered, high-speed running (above 5.5 m/s). Physical-load features are never reported per player. Distance and high-speed running can't be measured from broadcast video, so they are neutral (the training mean) for SkillCorner.
5. **Context per window:** match minute, goal difference, time since possession changed, type and team of the last on-ball event. DFL event times are aligned to tracking per half.
6. **Labels:** team, role (goalkeeper, defender, midfielder, forward), in or out of possession, and transition or settled.
7. **Scaling:** positions divided by (52.5, 34) m, velocities by 10 m/s, other features standardized with training statistics.
8. **Augmentation**, applied by the loader during training: each window is reflected across the long axis (y → −y) with probability 0.5.

## Rebuilding the data

```bash
cd exploratory-data-analysis/dfl_metrica
pip install -r requirements.txt
# python.org builds of Python may need: export SSL_CERT_FILE=$(python3 -c "import certifi; print(certifi.where())")
python3 preprocess.py --out . --raw-dir ../../raw          # version 1: downloads DFL and Metrica
python3 preprocess.py --version 2 --raw-dir ../../raw      # version 2: also downloads the 20 SkillCorner matches
python3 preprocess.py --version 3 --raw-dir ../../raw      # version 3
python3 check_data.py --processed ../../dataset-expansion/v2   # interface checks, counts, constant-velocity errors
```

Each match takes about 1–2 minutes. Raw downloads go to `raw/` (about 1.7 GB, not in git). `check_data.py` reports one known discrepancy: in `skillcorner_1899585`, a goal is missing from SkillCorner's events, so the goal-difference feature is off by one after it.

Loading in Python ([soccer_dataset.py](exploratory-data-analysis/dfl_metrica/soccer_dataset.py)):
```python
from soccer_dataset import SoccerWindows, make_loader
train = SoccerWindows("../../dataset-expansion/v2", "train", augment=True)
loader = make_loader(train, batch_size=64, shuffle=True)
batch = next(iter(loader))     # x_obs (64, 20, 23, 9), y_fut (64, 20, 23, 2) in metres, masks, context, ...
```
The full list of fields is in [exploratory-data-analysis/dfl_metrica/README.md](exploratory-data-analysis/dfl_metrica/README.md#what-one-item-contains).

## Layout

| path | contents |
|---|---|
| [exploratory-data-analysis/dfl_metrica/](exploratory-data-analysis/dfl_metrica/) | `preprocess.py`, the loader `soccer_dataset.py`, `check_data.py`, and a detailed README of the preprocessing decisions |
| [dataset-expansion/](dataset-expansion/) | licence notes, and `meta.json` / `matches.json` for versions 2 and 3 (normalization statistics, splits, per-match details) |
| [proposal/](proposal/) | the project proposal |

## Authors
- **Yash (Sahib) Sethi:** original DFL data extraction code.
- **Rayyan Aamir:** the rest of the pipeline (Metrica processing, the loader and checks), and the dataset expansion: SkillCorner, the velocity fix, and the 10 s history.

Team members, the model, and the results: see the [tactical-models README](https://github.com/hierarchical-tactics-football/tactical-models#authors).
