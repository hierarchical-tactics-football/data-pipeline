# Licence and terms check (2026-12-06)

The terms of the candidate extra sources, as read from their public pages on 2026-12-06, before we downloaded anything. We used SkillCorner and not PFF.

## SkillCorner open data ([GitHub](https://github.com/SkillCorner/opendata))
- **Licence:** MIT ("Copyright (c) 2020 SkillCorner"). MIT permits use, copying, modification and redistribution if the notice is kept. The text says "Software", so it doesn't explicitly address data, but it's the only licence given.
- **Attribution (a request, not a condition):** "if you use the data, we kindly ask that you credit SkillCorner and hope you'll notify us on Twitter". Credit SkillCorner in the report.
- **Data:** 10 matches from the 2024/25 Australian A-League. Broadcast tracking at 10 fps. Tracking files are `{id}_tracking_extrapolated.jsonl`, stored in **Git LFS**, so a clone without LFS gets pointer files only.
- **Off-camera players:** positions are extrapolated, and a per-player `is_detected` flag marks measured positions. That fits constraint 4: targets should use detected positions only.
- **Ball:** `ball_data` is given per frame, but how well the ball is detected is undocumented. Check this in the pilot.
- **Possession:** `possession {player_id, group}` per frame. No standard event data. "Dynamic events" and phases of play are SkillCorner's own outputs, so mapping to `EVENT_TYPES` will be partial.
- **Coordinates:** metres, origin at the centre of the pitch. Pitch size per match is in `{id}_match.json`.
- **Verdict:** OK to use for research. Redistributing the derived `.npz` is fine under MIT if the notice is kept.

## PFF FC, FIFA World Cup 2022 ([release post](https://www.blog.fc.pff.com/blog/pff-fc-release-2022-world-cup-data), [enhanced post](https://www.blog.fc.pff.com/blog/enhanced-2022-world-cup-dataset))
- **Licence:** **no licence or terms text found** on the public pages. The only wording is "If you intend to publish your findings on social media, please tag us @PFF_FC." Access is through a registration form ("fill out the form below to gain instant access"), and any terms attached to that form couldn't be read. `fc.pff.com/docs` returned HTTP 530. Support contact: fchelp@pff.com.
- **Data:** 64 matches. Tracking is per-game `{game_id}.jsonl.bz2`. Events are included, but the two posts disagree on the layout (one `events.json` vs one file per game). Metadata and roster CSVs are included.
- **Frame rate:** about 30 fps, *inferred* from kloppy's example timestamps (0.033 s apart), not documented.
- **Off-camera players:** kloppy's example shows NaN for some players, which suggests missing values rather than extrapolation. This is *unverified*, and no visibility flag is documented.
- **Ball and possession:** `ball_x/y/z`, `ball_state` and `ball_owning_team_id` are in kloppy's output.
- **Loader:** `kloppy.pff.load_tracking(meta_data=..., roster_meta_data=..., raw_data=..., coordinates="pff")`.
- **Verdict:** **blocked on terms.** We would have had to read the terms shown at registration, or email PFF, before downloading. Until redistribution is confirmed, don't commit derived files. Keep a download script plus checksums instead.

## Not needed
DFL (CC-BY 4.0) and Metrica are already in use. StatsBomb 360, SoccerNet and SoccerTrack were ruled out on fit, not licence: StatsBomb 360 has only event freeze frames, and the others are short clips or a different level of play.
