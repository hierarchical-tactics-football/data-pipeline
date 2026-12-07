# Dataset expansion: plan (written from the tactical-models side, 2026-12-06)

**For the Claude Code session in `data-pipeline`.** This plan comes from the model-training side. Read it with [../CLAUDE.md](../CLAUDE.md), [../plan.md](../plan.md) (§5 already lists candidate sources) and [../exploratory-data-analysis/dfl_metrica/README.md](../exploratory-data-analysis/dfl_metrica/README.md). Nothing here has been started. Verify every claim marked *unverified* before acting on it, and check with the user before downloading anything with restrictive terms.

## Status (2026-12-06, from the data-pipeline session)
**Two data versions, both kept:**
- **Version 1** is in `exploratory-data-analysis/dfl_metrica/` and is **frozen**. It is the data every earlier model was trained on, and the git tag `data-v1` marks it. Re-running `preprocess.py` (default `--version 1`) reproduces it exactly: `dfl_J03WN1` and `metrica_1` give identical arrays. The current loader gives identical items on it.
- **Version 2** is in `dataset-expansion/v2/` and is selected with `HTF_DATA_ROOT`.

Deadline: the initial report is extended to **Dec 15**. No training was run in this session; the laptop is off between sessions, so everything below that trains is listed under "To do".

**Done**
- [x] Step 2, licence check: [licences.md](licences.md). SkillCorner is MIT, so it's OK to use. **PFF is blocked** until the user reads the terms shown at registration.
- [x] Step 3, SkillCorner pilot: results in the table below.
- [x] Step 4, `preprocess.py --version 2`: the velocity leak is fixed (velocities use past positions only) and SkillCorner is added (all 20 matches; the README's "10" is out of date). Version 1 is unchanged: `metrica_1` re-run through the v1 path gives identical arrays, and `check_data.py --processed .` still passes. DFL wasn't re-run (it needs the large raw download).
- [x] Loader (`soccer_dataset.py`): the same keys, shapes and dtypes. Changes only affect data that has a `detected` array, plus NaN load values (neither exists in v1).
- [x] `check_data.py`: constant-velocity errors are scored on measured targets when `detected` exists.
- [x] `tactical-models/htf/train.py --train-matches KEY ...` and `scripts/learning_curve.sh` / `learning_curve_table.py` for Step 0. The smoke test passed. The full run was **stopped after 2 epochs** at the user's request.
- [x] All 20 SkillCorner matches processed into `dataset-expansion/v2/`. Raw files are in `data-pipeline/raw/` (1.7 GB, gitignored).

**To do (needs the laptop on, or Colab)**
- [x] **Done 2026-12-06:** v2 is complete (`v2/meta.json` written). `check_data.py --processed ../../dataset-expansion/v2` passes except for the one expected failure below. DFL/Metrica window counts, transitions and constant-velocity errors match version 1 exactly (17,232 / 7,766 windows). Train has 49,410 windows (30% transitions). SkillCorner constant velocity over all 20 matches: 0.93 / 2.81 / 7.99 m. Its printed hours assume 25 Hz; the true figure is 17.8 h.
- [x] **Build DFL + Metrica in version 2** (downloads the DFL raw XML from Hugging Face; about 1–2 min per match). This also writes `v2/meta.json`, which `SoccerWindows` needs:
  ```bash
  cd exploratory-data-analysis/dfl_metrica
  export SSL_CERT_FILE=$(python3 -c "import certifi; print(certifi.where())")   # python.org Python lacks CA certs
  python3 preprocess.py --version 2 --raw-dir ../../raw      # skips the 20 SkillCorner matches already done
  python3 check_data.py --processed ../../dataset-expansion/v2
  ```
  `check_data` will flag one expected failure: `skillcorner_1899585` gets a 1–1 score from events but 2–1 from metadata, because one goal is missing from SkillCorner's dynamic events. The goal-difference context for that match is off by one after the missing goal. Either accept this or patch the score from metadata.
- [ ] **Step 0 learning curve:** run `bash scripts/learning_curve.sh` in tactical-models. It takes up to about 7 h on the M2, so Colab is better. It uses v1 data; the gate decides whether to bother training on v2.
- [ ] **PFF:** the user registers and reads the terms. If research use is allowed, run the same pilot as below.
- [x] `dataset-expansion/v2/` committed (103 MB in 32 files, each under 8 MB, so no LFS needed). SkillCorner MIT notice in [v2/NOTICE.md](v2/NOTICE.md).
- [ ] Hand-off to the model side: [handoff.md](handoff.md) is written. Retrain on v2 once `meta.json` exists.

### SkillCorner pilot (all 20 matches processed)
| | SkillCorner (v2) | DFL (v1, for reference) |
|---|---|---|
| Matches | 20 (2024/25 A-League); 18 train, 2 held out as `skillcorner_test` | 7 |
| Raw rate | 10 fps (5 Hz = every 2nd frame) | 25 Hz |
| Ball in play | 639,039 frames (17.8 h), from kloppy's `ball_state` | 553,105 (6.1 h) |
| Windows (ball **detected** in all 40 steps) | **40,811** (36,983 train + 3,828 test) | 17,232 |
| Transitions | 29% (from per-frame possession) | 36% |
| Player positions measured | 64% median (54–73% per match); the rest are SkillCorner extrapolations, flagged by `is_detected` | 99.7% |
| Roles | from the position each player played most in the dynamic events; 0 unknown | DFL codes |
| Events | mapped from SkillCorner's dynamic events (not a true event feed): pass, set piece, shot, recovery, ball out, foul, other; engagements become duels with an unknown winner | DFL events |
| Score | from the running score in the events; 19/20 match the metadata | 7/7 |
| Load features | minutes only; distance and high-speed running are NaN (extrapolated tracks would invent them), so they become 0 after scaling | all three |
| Constant velocity, players, measured targets (1 match) | 0.88 / 2.65 / 7.57 m at 1 / 2 / 4 s; ball 28.9 m at 4 s | 0.86 / 2.54 / 7.17; ball 28.9 |

**Design decisions** (change them in `preprocess.py` / `soccer_dataset.py` if the team disagrees):
1. Ball positions that weren't detected are set to NaN, so the existing rule ("ball tracked in all 40 steps") means *detected*.
2. Extrapolated player positions are stored, with a `detected (F, 23)` array. Targets are always masked to detected positions. By default inputs use the extrapolations (`extrapolated_inputs=True`), because DFL inputs are complete. `False` masks them as well.
3. Velocities (v2, all sources) are a backward difference over 80 ms at 25 Hz or 100 ms at 10 Hz. The physical-load HSR also uses them.
4. Splits: val, test and Metrica are unchanged. Train = 5 DFL + 18 SkillCorner. `skillcorner_test` holds the 2 latest matches.

## Goal
Add tracking data so the models have more and more varied training matches, **without breaking the loader interface or the existing val/test/Metrica evaluation**. The team's hypothesis: 5 training matches are too few and too uniform for the networks to use their capacity.

## Why the team thinks data is the bottleneck (evidence from `tactical-models`)
All errors are ADE@4s on `val` (match J03WN1), in metres. Details are in `../tactical-models/findings.md`.

| observation | numbers |
|---|---|
| Every core ties on players | B3 1.85 ± 0.02, LSTM 1.87 ± 0.02, HRM 1.86 ± 0.01 (3 seeds each) |
| A 40-candidate architecture search didn't break the tie | every configuration's players fall in 1.84–1.86. A *smaller* model (558k vs 791k parameters) won the shared-settings stage |
| A bigger encoder overfits | the space-time attention candidate `st` (902k parameters) reached training loss 1.89 m while `val` stayed at 2.18–2.25 m (pooled over 23 agents). Its gap was 0.36 m, against 0.13 m for the smaller `kin` |
| Gains come from priors and inputs, not size | a damped-velocity anchor (`kin`) and HRM's view of the raw ball history (HRM + history, ball 7.63 ± 0.06 vs B3 7.90) |
| Every candidate model learns faster, then converges to the same end point | `kin`, `pointer`, `st`, `refine` each lead B3 at 19 epochs; the leads shrink to within noise |

**Caveat to keep in view:** this evidence fits a data limit, but `val` is a single match (47% transitions, the most of any match), so it is also noisy. More data from *other* competitions also brings distribution shift. Step 0 tests the hypothesis cheaply before any collection work.

## Step 0, the gate: a learning curve on the data we already have (about 3–4 h of training)
Train B3 (`python3 htf/train.py --core b3` in `tactical-models`) on 1, 2, 3, 4 and 5 of the training matches, same `val`, full schedule, 1 seed each (2 seeds for 1 and 3 matches if time allows). Plot `val` player and ball ADE@4s against the number of matches.
- **Still falling clearly at 5 matches** (e.g. more than ~0.05 m from 4 to 5): more data should help. Continue.
- **Flat from about 3 matches on:** more matches of the same kind won't help. Spend the effort elsewhere (the target noise floor, multimodality of the ball, the leak fix below), or only add data that is *different* (another league, more transitions).

This needs a way to train on a subset of matches. Either add a `split=[list of match keys]` (`SoccerWindows` already accepts a list) and a flag in `tactical-models/htf/train.py`, or ask the user to run it there. It's model-side work, so coordinate.

## Candidate sources
| source | what it is | fit | to verify first |
|---|---|---|---|
| **PFF FC, FIFA World Cup 2022** ([blog](https://www.blog.fc.pff.com/blog/enhanced-2022-world-cup-dataset)) | 64 matches, broadcast-derived tracking (via Sportlogiq) + events; kloppy has a `pff` loader | **Best size gain (~10×).** International, a different competition from DFL | **Licence and terms** (only "free with registration" and "tag @PFF_FC" found; no licence text found). Frame rate (*unverified*, about 30 fps). How off-camera players are represented (estimated vs missing). Whether redistribution of derived files is allowed |
| **SkillCorner open data** ([GitHub](https://github.com/SkillCorner/opendata)) | 10 matches, 2024/25 A-League, broadcast tracking at 10 fps, no manual correction; kloppy loads it | Small gain, a third league. Off-camera players are missing or extrapolated | Licence (a listing says MIT, *unverified*). Share of player-steps actually detected. Whether the ball is tracked well enough for the "ball tracked in all 40 steps" rule |
| DFL / IDSSE (in use) | 7 matches, CC-BY 4.0 | No more matches exist: Bassek et al. 2025 has 7, and no second release was found | – |
| Metrica (in use) | 3 matches | **Keep as the cross-dataset test only;** training on it removes the only out-of-provider test | – |
| SoccerNet-Tracking / GSR, SoccerTrack v2 | video-derived clips or university matches | Short clips, or a different level of play and pipeline. Not worth it for this project | – |
| StatsBomb 360 | event freeze frames | **Unsuitable:** no continuous tracking | – |

**Recommendation:** PFF first, if its terms allow research use. Then SkillCorner as a small third domain. Report each source separately.

## Constraints from the model side (don't break these)
1. **Same interface.** Same `.npz` keys and meanings, the same `SoccerWindows` items and shapes, 5 Hz, 4 s + 4 s windows, 1 s stride, 23 slots (0–10 home, 11–21 away, 22 ball), metres, the 9 node features, 3 context features, the shared `EVENT_TYPES`, roles 0–4. `tactical-models` imports the loader directly (`htf/data.py`); every model and test there assumes these.
2. **Keep the evaluation fixed.** `val` = J03WN1 and `test` = J03WR9 stay as they are, so all existing results remain comparable. **Add new matches to `train` only.** If a new source should be evaluated, give it its own named split (e.g. `pff_val`, `pff_test`), split by match, never mixed into `val`/`test`. `metrica` stays cross-dataset test only.
3. **Version the normalization.** Adding training matches changes `meta.json["norm"]`, so existing checkpoints would see differently scaled inputs. Write the expanded set as a new version (e.g. `meta.json` version 2 in a separate folder, or a `--data-version` option) and keep version 1 loadable. The model side will retrain on version 2 and compare at a fixed epoch count against version-1 runs.
4. **Masks, not invented data.** Broadcast tracking leaves players off-camera. Keep them `mask_obs`/`mask_fut = False`, rather than training on a provider's extrapolations, unless the provider flags which positions are measured. If it does, store that flag. Targets must only be measured positions. Report the share of masked player-steps per source (DFL is 99.7% tracked).
5. **Ball rule.** DFL windows require the ball tracked in all 40 steps. Broadcast data may lose the ball often. Report how many windows survive, and how the transition share changes (DFL 36%; the model side cares about transitions).
6. **Features that may not exist.** The physical-load features (minutes on pitch, distance covered, high-speed running) need full-match tracking; off-camera gaps undercount them. Possession, roles and the event vocabulary need mapping per provider (see README "Decisions beyond the proposal" 2–5 for how Metrica was handled). Where a feature can't be computed faithfully, set it to a documented neutral value and tell the model side. (`role_mode="gk_only"` is the precedent.)
7. **Fix the velocity leak while you're in `preprocess.py`.** Velocities are central differences at 25 Hz, so the velocity at the last observed step uses the position 40 ms into the forecast window. On players it matches the next 0.2 s of motion better than the previous 0.2 s (RMS 0.59 vs 0.72 m/s; `tactical-models/findings.md`, 2026-11-29). Fix: compute the last observed step's velocity (or all window velocities) with a backward difference, or from observed positions only. It changes every learned model's inputs, so do it **only in version 2**, and tell the model side, since all models must be retrained either way.
8. **Ethics** ([../CLAUDE.md](../CLAUDE.md), proposal §Ethics): never report load/fatigue features per player, no player identities or rankings. PFF and DFL name players: drop names from processed files. Don't commit raw provider files.

## Practical consequences for the model side
- **Training time scales with windows.** Today: 12,427 training windows; on Rayyan's M2 (MPS), B3 takes about 90 s per epoch and HRM about 2.3 min. With PFF (~64 × 2,500 ≈ 160k windows, *estimate*) an epoch is about 13× longer: about 20 min for B3 and 30 min for HRM, so a 60-epoch schedule is infeasible on the Mac. Expect to train on a Colab GPU (`tactical-models/candidate_architectures/colab.ipynb`), or with fewer epochs, which more data may need anyway.
- **Memory:** a match takes about 11 MB in memory once loaded (DFL J03WMX), so 70 matches is about 800 MB. `SoccerWindows` loads everything into RAM, which is fine.
- **Storage:** processed files are about 5 MB per match (50 MB in git today). 70+ matches is about 350 MB: use Git LFS or don't commit (keep a download script and checksums), and check the licence allows redistributing derived files.
- **Colab bundle:** `tactical-models/candidate_architectures/make_bundle.py` packs the train/val `.npz`. It will grow to about 350 MB; still uploadable, but slower.

## Steps
1. **Step 0 learning curve** (above), with the user or on the model side. Decide go / no-go.
2. **Licence check** for PFF and SkillCorner: write down the terms (research use, redistribution, attribution) in this folder. Ask the user before registering or downloading under terms that forbid redistribution or publication.
3. **Pilot one match per source** with kloppy: frame rate, coordinate system and pitch size, tracked share per agent, ball tracking, events and possession available, roles. Write a short per-source table like [../plan.md](../plan.md) §1.
4. **Extend `preprocess.py`** with a loader per source: resample to 5 Hz, the same coordinate frame, the masks, features, and the velocity fix in version 2. Keep the DFL/Metrica path producing identical version-1 output (`check_data.py` must still pass on version 1).
5. **Extend `check_data.py`** for version 2: interface checks, tracked shares, window and transition counts per source, constant-velocity (B2) errors per source as a sanity check (DFL players 0.86 / 2.54 / 7.17 m at 1 / 2 / 4 s).
6. **Hand-off note to `tactical-models`:** where version 2 lives, how to select it, the new split names, what changed (norm stats, velocities, any neutral features), and the window counts.
7. Update [../plan.md](../plan.md) (status, sources, changelog) and [../CLAUDE.md](../CLAUDE.md) (layout, commands).

## Verification
- `check_data.py` passes on version 1, **unchanged byte-for-byte**: compare `.npz` checksums before and after.
- Version 2 passes its new checks. Loader items have the same keys, shapes and dtypes as version 1 (one test that loads one window of each).
- Its B2 errors per source are plausible, and `val`/`test` windows are identical to version 1 apart from the velocity fix.
- On the model side: `python3 tests/test_models.py` and `python3 tests/test_candidate_architectures.py` in `tactical-models` still pass when pointed at version 2 (`HTF_DATA_ROOT`).

## Open questions for the user
- **Deadline.** The proposal's final report is in Week 5 (Dec 1–7). Collection, preprocessing and retraining on ~10× data will take days. Is this for the report, or for later work?
- Should new-source matches get their own val/test splits, or be training-only?
- Is broadcast-derived tracking acceptable as training data, given it is noisier than the DFL optical tracking?
