# Data version 2: hand-off to tactical-models (2026-12-06)

**Not ready to train yet.** `v2/meta.json` is written only after DFL + Metrica are rebuilt in v2. See "To do" in [plan.md](plan.md). Once it exists:

```bash
export HTF_DATA_ROOT=../data-pipeline/dataset-expansion/v2     # from tactical-models/
python3 tests/test_models.py && python3 tests/test_candidate_architectures.py
python3 htf/train.py --core b3 --epochs E --out runs/b3_v2_s0
```

## What changes for models
- **Training set:** 5 DFL + 18 SkillCorner matches. That's about 12.4k + 37.0k ≈ **49k windows**, 4× version 1, so an epoch takes about 4× longer. B3 at about 6 min per epoch on the M2 means 60 epochs is roughly 6 h, so use Colab or fewer epochs.
- **Unchanged:** `val` (J03WN1), `test` (J03WR9) and `metrica` contain the same windows as before. **New:** `skillcorner_test` (2 matches) for an in-domain check of the new source.
- **Velocities changed for every source:** they now use past positions only, which fixes the leak described in findings.md (2026-11-29). Version-1 checkpoints therefore see different inputs, so **retrain; don't fine-tune or compare checkpoints across versions.** Compare v1 and v2 runs at a fixed epoch count on `val`.
- **Normalization:** `meta.json["norm"]` is recomputed over the 23 training matches.
- **SkillCorner specifics:**
  - About 35% of player targets are masked (`mask_fut` = measured only), so always multiply the loss by `mask_fut`.
  - Inputs include extrapolated positions by default (`SoccerWindows(..., extrapolated_inputs=False)` masks them).
  - Distance covered and high-speed running are 0 (neutral) for SkillCorner players. Minutes on the pitch are real.
  - Events come from SkillCorner's own feed, so duels have an unknown winner (`last_event_by` = 0).
  - Roles are full (GK/DEF/MID/FWD).
- **Interface:** identical keys, shapes and dtypes; tested on one SkillCorner match with both input modes.

## Worth testing first
1. Learning curve on v1 (`bash scripts/learning_curve.sh`): is B3 still improving at 5 matches?
2. B3 v1 vs B3 v2 at the same epoch count, on `val`. Then B3 vs HRM on v2, to see whether the tie breaks with more data.
3. Also check v2 trained on DFL only (the velocity fix alone), to separate the two changes. Do this with `--train-matches` and the 5 DFL keys.
