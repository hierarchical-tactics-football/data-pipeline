"""Sanity checks for processed/: reproduces the proposal's EDA numbers and tests the loader.

    python check_data.py --processed processed --eda ../eda_stats.json

Exits non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

T_OBS, T_PRED = 20, 20
failures = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        failures.append(msg)


def cv_errors(a, T_OBS=T_OBS, T_PRED=T_PRED):
    """Constant-velocity error per horizon step (as eda.py: velocity over the last 0.4 s)."""
    errs = {"player": [], "ball": []}
    for f0 in a["win_frame"]:
        w = a["pos"][f0:f0 + T_OBS + T_PRED].astype(float)
        valid = ~np.isnan(w).any(axis=(0, 2))
        obs, fut = w[:T_OBS], w[T_OBS:]
        v = (obs[-1] - obs[-3]) / 2
        pred = obs[-1] + v * np.arange(1, T_PRED + 1)[:, None, None]
        err = np.linalg.norm(pred - fut, axis=-1)
        if "detected" in a:  # version 2 broadcast tracking: score measured targets only
            det = a["detected"][f0 + T_OBS:f0 + T_OBS + T_PRED, :22] & valid[None, :22]
            errs["player"].append(np.nansum(err[:, :22] * det, 1) / np.maximum(det.sum(1), 1))
            errs["ball"].append(err[:, 22])
            continue
        errs["player"].append(err[:, :22][:, valid[:22]].mean(axis=1))
        errs["ball"].append(err[:, 22])
    return {k: np.mean(v, axis=0) for k, v in errs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", type=Path, default=Path("processed"))
    ap.add_argument("--eda", type=Path, default=None, help="eda_stats.json from the proposal")
    args = ap.parse_args()
    infos = json.loads((args.processed / "matches.json").read_text())
    meta = json.loads((args.processed / "meta.json").read_text())
    eda = json.loads(args.eda.read_text()) if args.eda and args.eda.exists() else {}
    T_OBS, T_PRED = meta.get("t_obs", 20), meta.get("t_pred", 20)
    if T_OBS != 20:
        eda = {}  # the proposal's EDA numbers are for 4 s windows

    print("Splits")
    seen = [k for keys in meta["splits"].values() for k in keys]
    check(len(seen) == len(set(seen)), "no match is in two splits")
    check(all((args.processed / f"{k}.npz").exists() for k in seen), "every split match is processed")

    print("Per match: counts, events and constant-velocity error vs. eda_stats.json")
    sources = sorted({i["source"] for i in infos.values()})
    totals = {s: [0, 0, 0] for s in sources}
    cv_all = {s: [] for s in sources}
    for key, info in infos.items():
        src, mid = info["source"], info["match"]
        a = dict(np.load(args.processed / f"{key}.npz"))
        e = eda.get(f"{src}:{mid}")
        print(f" {key}: {info['windows']} windows, {info['transition_windows']} transitions, "
              f"{info['sequences']} sequences, score {info['score_from_events']}")
        if e:
            check(info["ball_in_play_frames"] == e["alive_frames"], f"{key} ball-in-play frames = EDA ({e['alive_frames']})")
            check(info["windows"] == e["windows"], f"{key} windows = EDA ({e['windows']})")
            if e["transition_windows"] is not None:
                check(info["transition_windows"] == e["transition_windows"],
                      f"{key} transition windows = EDA ({e['transition_windows']})")
        if info["score_metadata"] is not None:
            check(info["score_from_events"] == info["score_metadata"], f"{key} goals in events = final score")
        if src == "dfl":
            check(info["unknown_role_players"] == 0, f"{key} every tracked player has a role")
            q = [v for v in info["passer_ball_median_m"].values() if v is not None]
            check(max(q) < 3.5, f"{key} events aligned: passer-ball median {q} m (offsets {info['event_offset_s']})")
        cv = cv_errors(a, T_OBS, T_PRED)
        if e:
            for h, step in ((1, 5), (2, 10), (4, 20)):
                ours, theirs = cv["player"][step - 1], e["cv_player_by_horizon"][step - 1]
                check(abs(ours - theirs) < 0.01, f"{key} CV player error at {h} s: {ours:.3f} vs EDA {theirs:.3f}")
        cv_all[src].append((len(a["win_frame"]), cv))
        n = len(a["win_frame"])
        # windows lie inside one sequence and the ball is tracked throughout
        idx = a["win_frame"][:, None] + np.arange(T_OBS + T_PRED)
        check(not np.isnan(a["pos"][idx, 22]).any(), f"{key} ball tracked in every window frame")
        seg_end = np.append(a["seg_start"][1:], len(a["pos"]))
        check(bool(np.all(a["win_frame"] + T_OBS + T_PRED <= seg_end[a["win_seg"]])),
              f"{key} no window crosses a stoppage")
        t = a["win_time"]
        same = a["win_seq"][1:] == a["win_seq"][:-1]
        check(bool(np.allclose(np.diff(t)[same] * 60, 1.0, atol=1e-3)), f"{key} carry-over windows 1 s apart")
        players = a["pos"][:, :22, 0]
        gk = a["seg_gk"][np.searchsorted(a["seg_start"], np.arange(len(a["pos"])), side="right") - 1]
        home_gk_x = np.nanmean(np.where(gk[:, :11], players[:, :11], np.nan))
        away_gk_x = np.nanmean(np.where(gk[:, 11:], players[:, 11:], np.nan))
        check(home_gk_x < -25 and away_gk_x > 25,
              f"{key} home attacks +x in both halves (GK mean x: home {home_gk_x:.1f}, away {away_gk_x:.1f})")
        sp = np.linalg.norm(a["vel"], axis=-1)
        check(np.nanmax(sp[:, :22]) <= 12.5 + 1e-3 and np.nanmax(sp[:, 22]) <= 50 + 1e-3,
              f"{key} velocities physical (max player {np.nanmax(sp[:, :22]):.1f}, ball {np.nanmax(sp[:, 22]):.1f} m/s)")
        totals[src][0] += info["ball_in_play_frames"]
        totals[src][1] += n
        totals[src][2] += info["transition_windows"]

    for src in sources:
        e = eda.get(f"{src}:total")
        f, w, tr = totals[src]
        print(f" {src} total: {f} ball-in-play frames ({f / 25 / 3600:.1f} h), {w} windows, {tr} transitions")
        if e:
            check(f == e["alive_frames"] and w == e["windows"], f"{src} totals = Table 1 ({e['alive_frames']}, {e['windows']})")
        if cv_all[src]:
            wts = np.array([n for n, _ in cv_all[src]])
            pl = np.average([c["player"] for _, c in cv_all[src]], axis=0, weights=wts)
            bl = np.average([c["ball"] for _, c in cv_all[src]], axis=0, weights=wts)
            print(f"   CV player error 1/2/4 s: {pl[4]:.2f} / {pl[9]:.2f} / {pl[19]:.2f} m; ball at 4 s: {bl[19]:.1f} m")

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from soccer_dataset import SoccerWindows, carry_over_batches, collate, torch

    print("Loader (NumPy interface)")
    for split in ("train", "val", "test", "metrica"):
        ds = SoccerWindows(args.processed, split, augment=(split == "train"),
                           role_mode="gk_only" if split == "metrica" else "full")
        tr = ds.is_transition()
        print(f" {split}: {len(ds)} windows ({tr.mean():.0%} transitions), {len(ds.sequences())} sequences")
    ds = SoccerWindows(args.processed, "train", augment=True)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(ds), 2048, replace=False)
    items = [ds.get_numpy(int(i)) for i in idx]
    b = {k: np.stack([it[k] for it in items]) for k in items[0]}
    B = len(idx)
    expect = {"x_obs": (B, T_OBS, 23, 9), "mask_obs": (B, T_OBS, 23), "obs_pos": (B, T_OBS, 23, 2),
              "y_fut": (B, T_PRED, 23, 2), "mask_fut": (B, T_PRED, 23), "last_pos": (B, 23, 2),
              "agent_type": (B, 23), "team": (B, 23), "role": (B, 23), "context": (B, 3)}
    check(all(b[k].shape == v for k, v in expect.items()), "item shapes match the documented interface")
    check(all(np.isfinite(v).all() for v in b.values() if v.dtype.kind == "f"), "no NaN or inf")
    check(bool(b["mask_obs"][:, :, 22].all() and b["mask_fut"][:, :, 22].all()), "ball present at every step")
    frac = b["mask_obs"][:, :, :22].mean()
    check(0.95 < frac <= 1, f"{frac:.4f} of player-steps tracked")
    pv = np.linalg.norm(b["x_obs"][:, :, :22, 2:4], axis=-1).max() * 10
    bv = np.linalg.norm(b["x_obs"][:, :, 22, 2:4], axis=-1).max() * 10
    check(pv <= 12.5 + 1e-3 and bv <= 50 + 1e-3, f"no glitch velocities (max player {pv:.1f} m/s, ball {bv:.1f} m/s)")
    check(float(np.abs(b["x_obs"][..., [0, 1, 4, 5]]).max()) < 2.5, "positions normalized (|x| < 2.5)")
    check(bool((b["x_obs"][~b["mask_obs"]] == 0).all()), "missing agents have all-zero features")
    ctx = b["context"]
    print(f"   context mean {ctx.mean(0).round(2)}, std {ctx.std(0).round(2)}; "
          f"load features mean {b['x_obs'][..., :22, 6:].mean((0, 1, 2)).round(2)}")
    jump = np.linalg.norm(b["y_fut"][:, 0] - b["last_pos"], axis=-1)[b["mask_fut"][:, 0]]
    check(float(np.median(jump)) < 1.0, f"first forecast step continues the track (median step {np.median(jump):.2f} m)")
    vel_err = np.linalg.norm(b["x_obs"][:, -1, :, 2:4] * 10 * 0.2 - (b["y_fut"][:, 0] - b["last_pos"]), axis=-1)
    check(float(np.median(vel_err[:, :22][b["mask_fut"][:, 0, :22]])) < 0.15,
          f"velocity points along the motion (median one-step error {np.median(vel_err[:, :22]):.3f} m)")
    gk = b["role"] == 1
    x_last = b["last_pos"][..., 0]
    gk_in, gk_out = x_last[gk & (b["agent_type"] == 0)].mean(), x_last[gk & (b["agent_type"] == 1)].mean()
    check(gk_in < -20 and gk_out > 20, f"team in possession attacks +x (GK mean x: {gk_in:.1f} in possession, {gk_out:.1f} out)")
    check(bool(((b["agent_type"][:, :22] == 0).sum(1) == 11).all()), "11 slots per team typed in/out of possession")
    a0, a1 = ds.get_numpy(0, flip_y=False), ds.get_numpy(0, flip_y=True)
    check(np.allclose(a0["y_fut"][..., 1], -a1["y_fut"][..., 1]) and np.allclose(a0["y_fut"][..., 0], a1["y_fut"][..., 0]),
          "y-reflection flips y only")
    flips = np.mean([ds.get_numpy(0)["flipped_y"] for _ in range(400)])
    check(0.4 < flips < 0.6, f"augmentation applied to about half the windows ({flips:.2f})")
    val = SoccerWindows(args.processed, "val")
    check(not any(val.get_numpy(i)["flipped_y"] for i in range(50)), "no augmentation outside training")
    met = SoccerWindows(args.processed, "metrica", role_mode="gk_only")
    roles = np.stack([met.get_numpy(i)["role"] for i in range(0, len(met), 97)])
    check(bool(((roles[:, :22] == 1).sum(1) == 2).all()), "Metrica: one goalkeeper per team with gk_only roles")
    print(f"   last-event types in sample: {np.bincount(b['last_event'], minlength=9).tolist()}")

    print("Carry-over batches")
    ok, n_steps, n_reset, prev = True, 0, 0, None
    for batch, reset, active in carry_over_batches(ds, batch_size=32, seed=1):
        batch = {k: np.asarray(v) for k, v in batch.items()}
        reset, active = np.asarray(reset), np.asarray(active)
        if prev is not None:
            cont = active & ~reset
            ok &= bool((batch["seq"][cont] == prev["seq"][cont]).all())
            ok &= bool((batch["k"][cont] == prev["k"][cont] + 1).all())
            ok &= bool((batch["flipped_y"][cont] == prev["flipped_y"][cont]).all())
            # positions continue: this window starts 1 s after the previous one
            shift = np.abs(batch["obs_pos"][cont, 0] - prev["obs_pos"][cont, 5])
            same_frame = batch["flipped"][cont] == prev["flipped"][cont]
            ok &= bool((shift[same_frame] < 1e-4).all())
        n_reset += int(reset.sum())
        prev, n_steps = batch, n_steps + 1
        if n_steps == 150:
            break
    check(ok, f"lanes step through sequences 1 s at a time ({n_steps} steps, {n_reset} resets)")

    if torch is None:
        print("PyTorch not installed: skipped the DataLoader smoke test")
    else:
        from soccer_dataset import edge_features, make_loader
        tb = next(iter(make_loader(ds, batch_size=64, shuffle=True)))
        check(tb["x_obs"].dtype == torch.float32 and tuple(tb["x_obs"].shape) == (64, T_OBS, 23, 9), "torch DataLoader batch")
        ef = edge_features(tb["obs_pos"][:, -1], tb["team"], tb["mask_obs"][:, -1])
        check(tuple(ef.shape) == (64, 23, 23, 4), "edge features (B, N, N, 4)")
    return finish()


def finish():
    print(f"\n{len(failures)} check(s) failed" if failures else "\nAll checks passed")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
