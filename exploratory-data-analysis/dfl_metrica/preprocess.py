"""Preprocessing for the CSC413 soccer forecasting project (proposal Section 3, steps 1-6).

Turns the raw DFL (Bassek et al., 2025) and Metrica Sports tracking + event data into
compact per-match .npz files that `soccer_dataset.py` reads. Run once; training code
never needs kloppy.

    pip install -r requirements.txt
    python preprocess.py                         # downloads via kloppy, writes processed/
    python preprocess.py --raw-dir ~/kloppy_cache # reuse files kloppy already downloaded

What is stored (all at 5 Hz, ball-in-play frames only, raw physical units):
  * positions and velocities of 22 players + ball in metres and m/s, in a fixed frame where
    the HOME team attacks +x in both halves (the loader rotates each window so the team in
    possession attacks +x, proposal step 1);
  * per-player physical load: minutes on the pitch, distance covered, high-speed running;
  * per-frame context: match clock, score, possession, time since the last possession
    change, type and team of the last on-ball event;
  * a window index (8 s windows = 4 s observed + 4 s forecast, 1 s stride, inside one
    ball-in-play sequence) with phase labels and carry-over sequence ids.
Normalization statistics (step 6) are computed on the training matches only and saved
in processed/meta.json; the loader applies them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- constants
RAW_HZ = 25
STEP = 5                      # keep every 5th frame -> 5 Hz
HZ = RAW_HZ // STEP
T_OBS, T_PRED = 20, 20        # 4 s observed, 4 s forecast at 5 Hz
WIN = T_OBS + T_PRED
T_OBS_BY_VERSION = {1: 20, 2: 20, 3: 50}   # version 3: 10 s observed (everything else as version 2)
STRIDE = 5                    # 1 s between window starts, in 5 Hz steps
N_PER_TEAM = 11
N_AGENTS = 2 * N_PER_TEAM + 1  # slots 0-10 home, 11-21 away, 22 ball
BALL = N_AGENTS - 1
HSR_SPEED = 5.5               # m/s (19.8 km/h), the usual high-speed-running threshold
MAX_SPEED_PLAYER = 12.5       # m/s; a faster frame-to-frame jump is a tracking glitch
MAX_SPEED_BALL = 50.0         # m/s; hardest shots are about 45 m/s
DEFAULT_PITCH = (105.0, 68.0)

DFL_MATCHES = ["J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"]
METRICA_MATCHES = [1, 2, 3]
DFL_COMPETITION = {"J03WMX": "DFL-COM-000001", "J03WN1": "DFL-COM-000001"}  # others: 000002
DFL_FILES = {
    "meta": "DFL_02_01_matchinformation_{c}_DFL-MAT-{m}.xml",
    "event": "DFL_03_02_events_raw_{c}_DFL-MAT-{m}.xml",
    "tracking": "DFL_04_03_positions_raw_observed_{c}_DFL-MAT-{m}.xml",
}
DFL_URL = "https://huggingface.co/datasets/pysport/idsse-data/resolve/main/{f}"
METRICA_URL = "https://raw.githubusercontent.com/metrica-sports/sample-data/master/data/{f}"
METRICA_EVENT_FILES = {
    1: "Sample_Game_1/Sample_Game_1_RawEventsData.csv",
    2: "Sample_Game_2/Sample_Game_2_RawEventsData.csv",
    3: "Sample_Game_3/Sample_Game_3_events.json",
}

# SkillCorner open data (version 2 only): 2024/25 A-League, broadcast tracking at 10 fps, MIT.
# Ordered by date; the last two are held out as their own test split.
SKILLCORNER_MATCHES = [1874553, 1886347, 1899585, 1925299, 1927964, 1953632, 1959846, 1986691, 1996436,
                       1996435, 2006229, 2006363, 2007448, 2007721, 2010085, 2011166, 2013725, 2015213,
                       2016236, 2017461]
SKILLCORNER_HZ = 10
SKILLCORNER_URL = "https://media.githubusercontent.com/media/SkillCorner/opendata/master/data/matches/{m}/{f}"
SKILLCORNER_POSITION_ROLE = {  # player_position in the dynamic events
    "GK": 1, "LB": 2, "RB": 2, "LCB": 2, "RCB": 2, "CB": 2, "LWB": 2, "RWB": 2,
    "LDM": 3, "RDM": 3, "DM": 3, "LCM": 3, "RCM": 3, "CM": 3, "LM": 3, "RM": 3, "AM": 3,
    "LW": 4, "RW": 4, "CF": 4, "ST": 4, "LF": 4, "RF": 4,
}

# Match-level split (neighbouring windows overlap, so never split within a match).
SPLITS = {
    "train": [f"dfl_{m}" for m in ["J03WMX", "J03WOH", "J03WOY", "J03WPY", "J03WQQ"]],
    "val": ["dfl_J03WN1"],
    "test": ["dfl_J03WR9"],
    "metrica": [f"metrica_{g}" for g in METRICA_MATCHES],  # cross-dataset test only
}
# Version 2: SkillCorner added to train only; val/test/metrica unchanged so results stay comparable.
SPLITS_V2 = {
    **SPLITS,
    "train": SPLITS["train"] + [f"skillcorner_{m}" for m in SKILLCORNER_MATCHES[:-2]],
    "skillcorner_test": [f"skillcorner_{m}" for m in SKILLCORNER_MATCHES[-2:]],
}

ROLES = ["unknown", "goalkeeper", "defender", "midfielder", "forward"]
# DFL PlayingPosition codes (match information XML). kloppy maps only some of them.
DFL_POSITION_ROLE = {
    "TW": 1,
    "IVL": 2, "IVR": 2, "IVZ": 2, "LV": 2, "RV": 2,
    "DML": 3, "DLM": 3, "DMR": 3, "DRM": 3, "DMZ": 3, "HL": 3, "HR": 3, "LM": 3, "RM": 3,
    "ZM": 3, "ZO": 3, "OLM": 3, "ORM": 3,
    "STZ": 4, "STL": 4, "STR": 4, "LA": 4, "RA": 4, "HS": 4,
}
# Last on-ball event, shared by both providers. Carries exist only in Metrica game 3
# and are ignored here so the context means the same thing everywhere.
EVENT_TYPES = ["none", "pass", "set_piece", "shot", "duel", "recovery", "ball_out", "foul", "other"]
EV = {name: i for i, name in enumerate(EVENT_TYPES)}

NODE_FEATURES = [  # order of the last axis of x_obs in soccer_dataset.py
    "x", "y", "vx", "vy", "x_rel_ball", "y_rel_ball",
    "minutes_on_pitch", "distance_covered", "high_speed_running",
]
CONTEXT_FEATURES = ["match_minute", "goal_diff", "time_since_possession_change"]


# --------------------------------------------------------------------------- helpers
def role_from_position(position) -> int:
    """Map a kloppy PositionType to goalkeeper/defender/midfielder/forward."""
    if position is None:
        return 0
    name = getattr(position, "name", str(position))
    if name == "Unknown":
        return 0
    if name == "Goalkeeper":
        return 1
    if "Back" in name or name == "Defender":
        return 2
    if "Midfield" in name:
        return 3
    if any(k in name for k in ("Wing", "Forward", "Striker", "Attack")):
        return 4
    return 0


def clean_steps(p: np.ndarray, dt: float, max_speed: np.ndarray) -> np.ndarray:
    """Frame-to-frame displacements (F-1, A, 2); NaN where an agent jumps faster than max_speed."""
    d = p[1:] - p[:-1]
    too_fast = np.linalg.norm(d, axis=-1) > max_speed * dt
    d[too_fast] = np.nan
    return d


def central_diff(p: np.ndarray, dt: float, max_speed: np.ndarray) -> np.ndarray:
    """Velocity by central differences along axis 0 (p: (F, A, 2)).

    Next to a gap or a tracking glitch (a jump faster than max_speed, per agent) it falls
    back to the one-sided difference on the clean side, and is NaN if neither side is clean.
    """
    d = clean_steps(p, dt, max_speed) / dt
    fwd = np.concatenate([d, np.full_like(p[:1], np.nan)])   # p[t+1] - p[t]
    bwd = np.concatenate([np.full_like(p[:1], np.nan), d])   # p[t] - p[t-1]
    v = (fwd + bwd) / 2                                       # = (p[t+1] - p[t-1]) / 2dt
    v = np.where(np.isnan(v), fwd, v)
    return np.where(np.isnan(v), bwd, v)


def backward_diff(p: np.ndarray, dt: float, max_speed: np.ndarray, k: int = 1) -> np.ndarray:
    """Velocity from past positions only (version 2): mean of the last k clean steps ending at t.

    With k = 2 at 25 Hz this spans the same 80 ms as the central difference, but never looks
    ahead, so the last observed step no longer sees the first 40 ms of the forecast. Only the
    first frame of p (no past) falls back to the forward step; elsewhere a frame with no clean
    past step stays NaN (zero in the loader).
    """
    d = clean_steps(p, dt, max_speed) / dt                     # step t-1 -> t, at index t-1
    bwd = np.concatenate([np.full_like(p[:1], np.nan), d])     # step ending at t
    shifted = [np.concatenate([np.full_like(p[:j], np.nan), bwd[:len(bwd) - j]]) for j in range(k)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        v = np.nanmean(np.stack(shifted), axis=0)
    if len(d):
        v[0] = d[0]
    return v


def segments(alive: np.ndarray, period: np.ndarray):
    """(start, end) ranges of consecutive ball-in-play frames within one period (as eda.py)."""
    start = None
    for i in range(len(alive) + 1):
        ok = i < len(alive) and alive[i] and (start is None or period[i] == period[start])
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            yield start, i
            start = i if i < len(alive) and alive[i] else None


def forward_fill(values: np.ndarray, missing=-1) -> np.ndarray:
    out = values.copy()
    idx = np.where(out != missing, np.arange(len(out)), 0)
    np.maximum.accumulate(idx, out=idx)
    out = out[idx]
    out[: np.argmax(values != missing) if (values != missing).any() else len(values)] = missing
    return out


def _json_default(o):
    """Provider metadata sometimes holds lxml/NumPy scalars."""
    for cast in (int, float):
        try:
            v = cast(o)
            if v == o:
                return v
        except (TypeError, ValueError):
            pass
    return str(o)


def download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest)
    return dest


# --------------------------------------------------------------------------- loading
def dfl_source(match_id: str, kind: str, raw_dir: Path | None) -> str:
    """Local file if present (official name or kloppy-cache hash), else the download URL."""
    fname = DFL_FILES[kind].format(c=DFL_COMPETITION.get(match_id, "DFL-COM-000002"), m=match_id)
    url = DFL_URL.format(f=fname)
    if raw_dir is not None:
        for name in (fname, hashlib.sha256(url.encode()).hexdigest()):
            if (raw_dir / name).exists():
                return str(raw_dir / name)
    return url


def dfl_playing_positions(meta_source: str) -> dict:
    """PersonId -> PlayingPosition code from the DFL match information XML."""
    import xml.etree.ElementTree as ET
    from kloppy.io import open_as_file

    with open_as_file(meta_source) as f:
        root = ET.parse(f).getroot()
    return {el.get("PersonId"): el.get("PlayingPosition") for el in root.iter("Player")}


def load_dfl(match_id: str, raw_dir: Path | None):
    from kloppy import sportec

    meta = dfl_source(match_id, "meta", raw_dir)
    tracking = sportec.load_tracking(
        raw_data=dfl_source(match_id, "tracking", raw_dir), meta_data=meta, coordinates="secondspectrum"
    )
    events = sportec.load_event(
        event_data=dfl_source(match_id, "event", raw_dir), meta_data=meta, coordinates="secondspectrum"
    )
    return tracking, events


def load_metrica(game: int, raw_dir: Path | None):
    from kloppy import metrica

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Metrica has no pitch size; kloppy assumes 105 x 68
        tracking = metrica.load_open_data(match_id=game, coordinates="secondspectrum")
    cache = (raw_dir or Path("raw")) / "metrica"
    f = METRICA_EVENT_FILES[game]
    path = download(METRICA_URL.format(f=f), cache / Path(f).name)
    return tracking, path


def load_skillcorner(match_id: int, raw_dir: Path | None):
    """Tracking from local files (downloaded on first use; the .jsonl files are in Git LFS)."""
    from kloppy import skillcorner

    d = (raw_dir or Path("raw")) / "skillcorner" / str(match_id)
    files = {k: f"{match_id}_{k}" for k in ("match.json", "tracking_extrapolated.jsonl", "dynamic_events.csv")}
    for f in files.values():
        download(SKILLCORNER_URL.format(m=match_id, f=f), d / f)
    tracking = skillcorner.load(meta_data=str(d / files["match.json"]),
                                raw_data=str(d / files["tracking_extrapolated.jsonl"]),
                                coordinates="secondspectrum", include_empty_frames=True)
    return tracking, d


def skillcorner_detected(d: Path, match_id, frame_id: np.ndarray, player_ids: list):
    """is_detected per frame for players (F, P) and ball (F,), aligned to kloppy's frame ids.

    SkillCorner fills off-camera players and the ball with extrapolated positions; only
    detected positions may be used as targets.
    """
    col = {p: i for i, p in enumerate(player_ids)}
    row = {int(f): i for i, f in enumerate(frame_id)}
    det = np.zeros((len(frame_id), len(player_ids)), dtype=bool)
    ball = np.zeros(len(frame_id), dtype=bool)
    with open(d / f"{match_id}_tracking_extrapolated.jsonl") as fh:
        for line in fh:
            fr = json.loads(line)
            i = row.get(int(fr["frame"]))
            if i is None:
                continue
            for pd_ in fr.get("player_data") or []:
                j = col.get(str(pd_["player_id"]))
                if j is not None:
                    det[i, j] = bool(pd_.get("is_detected"))
            b = fr.get("ball_data") or {}
            ball[i] = b.get("x") is not None and bool(b.get("is_detected"))
    return det, ball


# --------------------------------------------------------------------------- events
def dfl_events(events_ds, team_index: dict):
    """List of (period, seconds, type_id, team, goal_for) from a kloppy EventDataset."""
    rows = []
    for e in events_ds.events:
        t = e.event_type.name
        team = team_index.get(e.team.team_id, -1) if e.team is not None else -1
        if t == "PASS":
            sp = any(type(q).__name__ == "SetPieceQualifier" for q in (e.qualifiers or []))
            kind = EV["set_piece"] if sp else EV["pass"]
        elif t == "SHOT":
            kind = EV["shot"]
        elif t == "RECOVERY":
            kind = EV["recovery"]
        elif t == "BALL_OUT":
            kind = EV["ball_out"]
        elif t in ("FOUL_COMMITTED", "CARD"):
            kind = EV["foul"]
        elif t == "GENERIC" and e.event_name == "TacklingGame":
            kind = EV["duel"]
            team = team_index.get((e.raw_event or {}).get("WinnerTeam"), -1)  # duel winner
        elif t == "GENERIC" and e.event_name == "OtherBallAction":
            kind = EV["other"]
        else:
            continue  # substitutions, deleted events, VAR checks, ...
        goal_for = -1
        result = getattr(getattr(e, "result", None), "name", "")
        if t == "SHOT" and result == "GOAL":
            goal_for = team
        elif t == "SHOT" and result == "OWN_GOAL":
            goal_for = 1 - team if team >= 0 else -1
        rows.append((e.period.id, e.timestamp.total_seconds(), kind, team, goal_for, e.player))
    return rows


def metrica_events(path: Path, team_index: dict):
    """List of (period, frame_id, type_id, team, goal_for, is_possession_event)."""
    import pandas as pd

    rows = []
    if path.suffix == ".csv":
        ev = pd.read_csv(path)
        recs = [
            (r.Period, int(r["Start Frame"]), r.Type, str(r.Subtype), {"Home": 0, "Away": 1}[r.Team])
            for _, r in ev.iterrows()
        ]
    else:
        data = json.loads(path.read_text())["data"]
        recs = []
        for d in data:
            sub = d.get("subtypes")
            sub = sub if isinstance(sub, list) else ([sub] if sub else [])
            recs.append((d["period"], int(d["start"]["frame"]), d["type"]["name"],
                         "-".join(s["name"] for s in sub), team_index.get(d["team"]["id"], -1)))
    mapping = {"PASS": EV["pass"], "SET PIECE": EV["set_piece"], "SHOT": EV["shot"],
               "CHALLENGE": EV["duel"], "RECOVERY": EV["recovery"], "BALL OUT": EV["ball_out"],
               "FAULT RECEIVED": EV["foul"], "CARD": EV["foul"], "BALL LOST": EV["other"]}
    possession_types = {"PASS", "SET PIECE", "SHOT", "RECOVERY", "BALL LOST", "CARRY"}
    prev = None
    for period, frame, typ, sub, team in recs:
        kind = mapping.get(typ, -1)
        if typ == "CHALLENGE" and "LOST" in sub.upper() and team >= 0:
            team = 1 - team  # as for DFL, a duel belongs to its winner
        # A Metrica set piece is logged as SET PIECE followed by the PASS/SHOT that takes it.
        if typ == "PASS" and prev is not None and prev[2] == "SET PIECE" and prev[1] == frame:
            kind = EV["set_piece"]
        goal_for = team if typ == "SHOT" and "GOAL" in sub.upper() else -1
        rows.append((int(period), frame, kind, team, goal_for, typ in possession_types))
        prev = (period, frame, typ)
    return rows


def skillcorner_events(d: Path, match_id, team_index: dict, home_team_id):
    """On-ball events and goals from SkillCorner's dynamic events.

    Returns (rows, goals, positions): rows are (frame, type_id, team) with frame the tracking
    frame id; goals are (frame, team) found where the running score changes; positions maps
    player id -> the position he played most often (for roles).
    SkillCorner is not an event provider: player possessions are mapped by how they end,
    engagements become duels with an unknown winner (team -1), and a possession ending in a
    throw-in, goal kick or corner becomes ball_out.
    """
    import pandas as pd

    ev = pd.read_csv(d / f"{match_id}_dynamic_events.csv", low_memory=False)
    team_index = {str(k): v for k, v in team_index.items()}  # kloppy ids may be int or str
    end_map = {"pass": EV["pass"], "shot": EV["shot"], "clearance": EV["other"],
               "possession_loss": EV["other"], "direct_regain": EV["recovery"],
               "indirect_regain": EV["recovery"], "foul_suffered": EV["foul"],
               "foul_committed": EV["foul"], "direct_disruption": EV["other"],
               "indirect_disruption": EV["other"]}
    set_piece = ("throw_in", "free_kick", "corner", "goal_kick")
    rows = []
    for r in ev.itertuples(index=False):
        team = team_index.get(str(int(r.team_id)), -1) if pd.notna(r.team_id) else -1
        if r.event_type == "player_possession":
            kind = end_map.get(str(r.end_type), -1)
            before, after = str(r.game_interruption_before), str(r.game_interruption_after)
            if kind == EV["pass"] and before.startswith(set_piece):
                kind = EV["set_piece"]
            if after.startswith(("throw_in", "goal_kick", "corner")):
                kind = EV["ball_out"]
            if kind >= 0:
                rows.append((int(r.frame_end), kind, team))
        elif r.event_type == "on_ball_engagement":  # a regain is a recovery; otherwise the winner is unknown
            if str(r.end_type).endswith("regain"):
                rows.append((int(r.frame_end), EV["recovery"], team))
            else:
                rows.append((int(r.frame_start), EV["duel"], -1))
    # running score from each event's team_score / opponent_team_score
    home = (ev["team_id"] == home_team_id)
    h = np.where(home, ev["team_score"], ev["opponent_team_score"]).astype(float)
    a = np.where(home, ev["opponent_team_score"], ev["team_score"]).astype(float)
    order = np.argsort(ev["frame_start"].to_numpy(), kind="stable")
    goals, prev = [], (0.0, 0.0)
    for i in order:
        if np.isnan(h[i]) or np.isnan(a[i]):
            continue
        for team, (now, before) in enumerate(((h[i], prev[0]), (a[i], prev[1]))):
            goals += [(int(ev["frame_start"].iloc[i]), team)] * max(0, int(now - before))
        prev = (max(prev[0], h[i]), max(prev[1], a[i]))
    positions = (ev.dropna(subset=["player_id", "player_position"])
                 .groupby("player_id")["player_position"].agg(lambda s: s.mode().iloc[0]).to_dict())
    return rows, goals, {str(int(k)): v for k, v in positions.items()}


def estimate_event_offset(ts, period, rows, pid_to_col, pos_static_xy, ball_xy):
    """Per-period offset (s) to add to DFL event times so passers are closest to the ball."""
    offsets, quality = {}, {}
    grid = np.round(np.arange(-3.0, 3.0001, 0.04), 2)
    for p in np.unique(period):
        idx = np.where(period == p)[0]
        tp = ts[idx]
        passes = [(t, pid_to_col[pl.player_id]) for (pp, t, k, _, _, pl) in rows
                  if pp == p and k in (EV["pass"], EV["set_piece"]) and pl is not None
                  and pl.player_id in pid_to_col]
        if not passes:
            offsets[int(p)], quality[int(p)] = 0.0, None
            continue
        t = np.array([x[0] for x in passes])
        col = np.array([x[1] for x in passes])
        med = []
        for off in grid:
            i = idx[np.clip(np.searchsorted(tp, t + off), 0, len(idx) - 1)]
            d = np.linalg.norm(pos_static_xy[i, col] - ball_xy[i], axis=-1)
            med.append(np.nanmedian(d))
        best = int(np.nanargmin(med))
        offsets[int(p)], quality[int(p)] = float(grid[best]), round(float(med[best]), 2)
    return offsets, quality


# --------------------------------------------------------------------------- main per match
def process_match(source: str, match_id, raw_dir: Path | None, version: int = 1) -> tuple[dict, dict]:
    """version 1: the original output (central-difference velocities), kept byte-identical.
    version 2: velocities from past positions only (backward_diff); SkillCorner supported."""
    t_start = time.time()
    raw_hz = SKILLCORNER_HZ if source == "skillcorner" else RAW_HZ
    step5 = raw_hz // HZ                     # raw frames per 5 Hz step
    if version == 1:
        vel_fn = central_diff
    else:
        def vel_fn(p, dt, ms):
            return backward_diff(p, dt, ms, k=max(1, round(0.08 * raw_hz)))
    if source == "dfl":
        tracking, events_ds = load_dfl(match_id, raw_dir)
    elif source == "metrica":
        tracking, events_path = load_metrica(match_id, raw_dir)
    else:
        assert version >= 2, "SkillCorner is only in version 2"
        tracking, sc_dir = load_skillcorner(match_id, raw_dir)
    md = tracking.metadata
    df = tracking.to_df()

    # ---- players, teams, roles
    team_index = {t.team_id: (0 if t.ground.name == "HOME" else 1) for t in md.teams}
    pinfo = {p.player_id: (team_index[t.team_id], role_from_position(p.starting_position), p.jersey_no)
             for t in md.teams for p in t.players}
    player_ids = sorted({c[:-2] for c in df.columns if c.endswith("_x") and c != "ball_x"})
    P = len(player_ids)
    p_team = np.array([pinfo[p][0] for p in player_ids], dtype=np.int8)
    p_role = np.array([pinfo[p][1] for p in player_ids], dtype=np.int8)
    if source == "dfl":
        codes = dfl_playing_positions(dfl_source(match_id, "meta", raw_dir))
        p_role = np.array([DFL_POSITION_ROLE.get(codes.get(p), r) for p, r in zip(player_ids, p_role)],
                          dtype=np.int8)  # substitutes without a listed position take the role of the player they replace
        col = {p: i for i, p in enumerate(player_ids)}
        for e in sorted((e for e in events_ds.events if e.event_type.name == "SUBSTITUTION"),
                        key=lambda e: (e.period.id, e.timestamp)):
            off, on = getattr(e, "player", None), getattr(e, "replacement_player", None)
            if off is not None and on is not None and off.player_id in col and on.player_id in col:
                if p_role[col[on.player_id]] == 0:
                    p_role[col[on.player_id]] = p_role[col[off.player_id]]
    if source == "skillcorner":  # the position actually played (covers substitutes)
        home_id = next(int(t.team_id) for t in md.teams if t.ground.name == "HOME")
        sc_rows, sc_goals, sc_pos = skillcorner_events(sc_dir, match_id, team_index, home_id)
        p_role = np.array([SKILLCORNER_POSITION_ROLE.get(sc_pos.get(p), r) for p, r in zip(player_ids, p_role)],
                          dtype=np.int8)
    p_jersey = np.array([int(pinfo[p][2] or 0) for p in player_ids], dtype=np.int16)

    # ---- step 1: pitch-centred metres
    xy = np.stack([df[[f"{p}_x" for p in player_ids] + ["ball_x"]].to_numpy(float),
                   df[[f"{p}_y" for p in player_ids] + ["ball_y"]].to_numpy(float)], axis=-1)  # (F, P+1, 2)
    period = df["period_id"].to_numpy().astype(np.int8)
    ts = df["timestamp"].dt.total_seconds().to_numpy()  # seconds since the period started
    frame_id = df["frame_id"].to_numpy().astype(np.int64)
    F = len(df)
    if source == "skillcorner":
        det_players, det_ball = skillcorner_detected(sc_dir, match_id, frame_id, player_ids)
        xy[~det_ball, -1] = np.nan  # extrapolated ball positions are never used

    # Goalkeeper per team and period: the provider's role, else the player whose mean x is
    # furthest from his team's (works for Metrica, which has no positions).
    gk_inferred = np.zeros(P, dtype=bool)
    home_flip = {}
    for p in np.unique(period):
        m = period == p
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean_x = np.nanmean(xy[m, :P, 0], axis=0)
        frac = (~np.isnan(xy[m, :P, 0])).mean(axis=0)
        gk_x = {}
        for team in (0, 1):
            # players on the pitch for at least half of this half (late subs can skew means)
            cand = np.where((p_team == team) & (frac >= 0.5))[0]
            listed = cand[p_role[cand] == 1]
            if len(listed):
                gk = listed[np.argmax(frac[listed])]
            else:
                team_mean = np.mean(mean_x[cand])
                gk = cand[np.argmax(np.abs(mean_x[cand] - team_mean))]
            gk_inferred[gk] = True
            gk_x[team] = mean_x[gk]
        assert np.sign(gk_x[0]) != np.sign(gk_x[1]), f"{source} {match_id}: goalkeepers on the same side"
        home_flip[int(p)] = bool(gk_x[0] > 0)  # home defends +x, so it attacks -x: rotate
    if source == "dfl":
        mismatch = [player_ids[i] for i in np.where(gk_inferred != (p_role == 1))[0]
                    if not (p_role[i] == 1 and np.isnan(xy[:, i, 0]).all())]
        if mismatch:
            print(f"  warning: inferred goalkeepers differ from metadata for {mismatch}")
    flip_frame = np.array([home_flip[int(p)] for p in period])
    xy[flip_frame] *= -1  # 180-degree rotation: home attacks +x in both halves

    # ---- step 2: velocities by central differences at 25 Hz, ball-in-play mask.
    # vel_all covers whole periods (for running load); window velocities are recomputed
    # inside each ball-in-play sequence below, so they never difference across a stoppage.
    max_speed = np.r_[np.full(P, MAX_SPEED_PLAYER), MAX_SPEED_BALL]  # per agent column
    vel = np.full_like(xy, np.nan)
    for p in np.unique(period):
        m = np.where(period == p)[0]
        vel[m] = vel_fn(xy[m], 1.0 / raw_hz, max_speed)
    state = df["ball_state"].astype(str).str.lower()
    if state.str.contains("alive").any():
        alive = state.str.contains("alive").to_numpy()
    else:  # Metrica: no ball state; the ball is untracked while out of play
        alive = ~np.isnan(xy[:, -1]).any(axis=-1)
    if source == "skillcorner":  # kloppy skips frames with no period: never bridge such a gap
        alive &= np.r_[True, np.diff(frame_id) == 1]

    # ---- physical load at 25 Hz (cumulative over the match)
    tracked = ~np.isnan(xy[:, :P, 0])
    step = np.zeros((F, P))
    for p in np.unique(period):
        m = np.where(period == p)[0]
        step[m[1:]] = np.nan_to_num(np.linalg.norm(clean_steps(xy[m, :P], 1.0 / raw_hz, max_speed[:P]), axis=-1))
    speed = np.nan_to_num(np.linalg.norm(vel[:, :P], axis=-1))
    minutes = np.cumsum(tracked, axis=0) / raw_hz / 60.0
    distance = np.cumsum(step, axis=0)
    hsr = np.cumsum(step * (speed > HSR_SPEED), axis=0)
    if source == "skillcorner":
        # Off-camera players are extrapolated, so distance and high-speed running would be
        # invented: store NaN, which the loader maps to the training mean (0 after scaling).
        distance[:] = np.nan
        hsr[:] = np.nan

    # ---- possession (0 home, 1 away, -1 unknown) and events
    if source == "dfl":
        owner = df["ball_owning_team_id"].map(team_index).fillna(-1).to_numpy().astype(np.int8)
        rows = dfl_events(events_ds, team_index)
        pid_to_col = {p: i for i, p in enumerate(player_ids)}
        offsets, quality = estimate_event_offset(ts, period, rows, pid_to_col, xy, xy[:, -1])
        by_period = {int(p): np.where(period == p)[0] for p in np.unique(period)}
        ev_frame = []
        for (pp, t, kind, team, goal_for, _) in rows:
            idx = by_period[pp]
            ev_frame.append(idx[min(np.searchsorted(ts[idx], t + offsets[pp]), len(idx) - 1)])
        ev = [(fi, r[2], r[3], r[4]) for fi, r in zip(ev_frame, rows)]
        possession = owner
        event_info = {"n_events": len(events_ds.events), "n_passes": sum(r[2] in (1, 2) for r in rows),
                      "n_shots": sum(r[2] == EV["shot"] for r in rows),
                      "event_offset_s": offsets, "passer_ball_median_m": quality}
    elif source == "skillcorner":
        sc_team = {str(k): v for k, v in team_index.items()}
        owner = np.array([sc_team.get(str(int(v)), -1) if v == v else -1
                          for v in df["ball_owning_team_id"]], dtype=np.int8)
        possession = np.where(alive, owner, -1).astype(np.int8)
        ev_frame = np.clip(np.searchsorted(frame_id, [r[0] for r in sc_rows]), 0, F - 1)
        ev = [(fi, r[1], r[2], -1) for fi, r in zip(ev_frame, sc_rows)]
        goal_frames = np.clip(np.searchsorted(frame_id, [g[0] for g in sc_goals]), 0, F - 1)
        ev += [(fi, -1, -1, g[1]) for fi, g in zip(goal_frames, sc_goals)]  # kind -1: score only
        event_info = {"n_events": len(sc_rows), "n_passes": sum(r[1] in (1, 2) for r in sc_rows),
                      "n_shots": sum(r[1] == EV["shot"] for r in sc_rows), "event_offset_s": 0.0,
                      "player_detected_share": round(float(det_players[alive][tracked[alive]].mean()), 3),
                      "ball_detected_share_in_play": round(float(det_ball[alive].mean()), 3)}
    else:
        rows = metrica_events(events_path, team_index)
        ev_frame = np.clip(np.searchsorted(frame_id, [r[1] for r in rows]), 0, F - 1)
        ev = [(fi, r[2], r[3], r[4]) for fi, r in zip(ev_frame, rows) if r[2] >= 0]
        possession = np.full(F, -1, dtype=np.int8)
        for fi, r in zip(ev_frame, rows):
            if r[5] and r[3] >= 0:
                possession[fi] = r[3]
        possession = np.concatenate([forward_fill(possession[period == p]) for p in np.unique(period)])
        event_info = {"n_events": len(rows), "n_passes": sum(r[2] in (1, 2) for r in rows),
                      "n_shots": sum(r[2] == EV["shot"] for r in rows), "event_offset_s": 0.0}
    ev.sort(key=lambda r: r[0])
    on_ball = [r for r in ev if r[1] >= 0]  # SkillCorner goal rows (kind -1) only move the score
    ev_f = np.array([r[0] for r in on_ball], dtype=np.int64)
    ev_kind = np.array([r[1] for r in on_ball], dtype=np.int8)
    ev_team = np.array([r[2] for r in on_ball], dtype=np.int8)

    # ---- step 4: context per 25 Hz frame
    clock = (period.astype(float) - 1) * 45.0 + ts / 60.0
    score = np.zeros((F, 2), dtype=np.int8)
    goals = [(r[0], r[3]) for r in ev if r[3] >= 0]
    for g_frame, g_team in goals:
        score[g_frame + 1:, g_team] += 1
    since_change = np.zeros(F)
    for p in np.unique(period):
        idx = np.where(period == p)[0]
        known = forward_fill(possession[idx])
        last_change = 0
        for j in range(1, len(idx)):
            if known[j] >= 0 and known[j - 1] >= 0 and known[j] != known[j - 1]:
                last_change = j
            since_change[idx[j]] = (j - last_change) / raw_hz
    j = np.searchsorted(ev_f, np.arange(F), side="right") - 1
    same_period = (j >= 0) & (period[np.clip(ev_f[np.clip(j, 0, None)], 0, F - 1)] == period)
    last_event = np.where(same_period, ev_kind[np.clip(j, 0, None)], 0).astype(np.int8)
    last_event_team = np.where(same_period, ev_team[np.clip(j, 0, None)], -1).astype(np.int8)

    # ---- step 3 + 5: ball-in-play sequences, slots, windows, phase labels
    t_obs = T_OBS_BY_VERSION[version]
    win_len = (t_obs + T_PRED) * step5
    out = {k: [] for k in ["pos", "vel", "load", "possession", "clock", "period", "score", "since_change",
                           "last_event", "last_event_team", "frame_id"]}
    seg_slots, seg_roles, seg_gk, seg_start5 = [], [], [], []
    win = {k: [] for k in ["frame", "seg", "seq", "k", "transition", "poss", "time"]}
    n_frames5, seq_id, n_alive = 0, -1, int(alive.sum())
    for s, e in segments(alive, period):
        starts = list(range(s, e - win_len + 1, STRIDE * step5))
        valid_starts = [w0 for w0 in starts
                        if not np.isnan(xy[np.arange(w0, w0 + win_len, step5), -1]).any()]
        if not valid_starts:
            continue
        # slots: the players of each team present in this sequence, ordered by role then jersey
        present = (~np.isnan(xy[s:e, :P, 0])).sum(axis=0)
        slots = []
        for team in (0, 1):
            cand = [i for i in np.where((p_team == team) & (present > 0))[0]]
            if len(cand) > N_PER_TEAM:  # tracking overlap: keep the most-tracked players
                cand = sorted(cand, key=lambda i: -present[i])[:N_PER_TEAM]
            cand = sorted(cand, key=lambda i: (not gk_inferred[i], p_role[i] or 9, p_jersey[i]))
            slots += cand + [-1] * (N_PER_TEAM - len(cand))
        slots = np.array(slots)
        cols = np.concatenate([np.where(slots >= 0, slots, P), [P]])  # P = ball column
        frames = np.arange(s, e, step5)
        sub = xy[frames][:, cols]
        sub[:, :2 * N_PER_TEAM][:, slots < 0] = np.nan  # empty slots (e.g. after a red card)
        vsub = vel_fn(xy[s:e], 1.0 / raw_hz, max_speed)[frames - s][:, cols]
        vsub[:, :2 * N_PER_TEAM][:, slots < 0] = np.nan
        load = np.stack([minutes, distance, hsr], axis=-1)[frames][:, np.where(slots >= 0, slots, 0)]
        load[:, slots < 0] = 0
        out["pos"].append(sub.astype(np.float32))
        out["vel"].append(vsub.astype(np.float32))
        out["load"].append(load.astype(np.float32))
        if source == "skillcorner":  # measured (True) vs extrapolated (False), same layout as pos
            dsub = np.concatenate([det_players, det_ball[:, None]], axis=1)[frames][:, cols]
            dsub[:, :2 * N_PER_TEAM][:, slots < 0] = False
            out.setdefault("detected", []).append(dsub)
        for k, arr in [("possession", possession), ("clock", clock), ("period", period), ("score", score),
                       ("since_change", since_change), ("last_event", last_event),
                       ("last_event_team", last_event_team), ("frame_id", frame_id)]:
            out[k].append(arr[frames])
        seg = len(seg_slots)
        seg_slots.append(slots)
        seg_roles.append(np.where(slots >= 0, p_role[np.clip(slots, 0, None)], 0))
        seg_gk.append(np.where(slots >= 0, gk_inferred[np.clip(slots, 0, None)], False))
        seg_start5.append(n_frames5)
        prev_k = None
        for w0 in valid_starts:
            k = (w0 - s) // (STRIDE * step5)
            if prev_k is None or k != prev_k + 1:
                seq_id += 1  # a skipped window (untracked ball) breaks carry-over
            prev_k = k
            last_obs = w0 + (t_obs - 1) * step5
            span = possession[last_obs - raw_hz: w0 + win_len]
            span = span[span >= 0]
            obs_poss = possession[w0: last_obs + 1]
            obs_poss = obs_poss[obs_poss >= 0]
            win["frame"].append(n_frames5 + (w0 - s) // step5)
            win["seg"].append(seg)
            win["seq"].append(seq_id)
            win["k"].append(k)
            win["transition"].append(len(np.unique(span)) > 1)
            win["poss"].append(obs_poss[-1] if len(obs_poss) else -1)
            win["time"].append(clock[w0])
        n_frames5 += len(frames)

    arrays = {k: np.concatenate(v) for k, v in out.items()}
    arrays["pos"] = arrays["pos"].astype(np.float32)
    arrays.update({
        "seg_slots": np.stack(seg_slots).astype(np.int16),
        "seg_role": np.stack(seg_roles).astype(np.int8),
        "seg_gk": np.stack(seg_gk),
        "seg_start": np.array(seg_start5, dtype=np.int32),
        "win_frame": np.array(win["frame"], dtype=np.int32),
        "win_seg": np.array(win["seg"], dtype=np.int32),
        "win_seq": np.array(win["seq"], dtype=np.int32),
        "win_k": np.array(win["k"], dtype=np.int32),
        "win_transition": np.array(win["transition"], dtype=bool),
        "win_poss": np.array(win["poss"], dtype=np.int8),
        "win_time": np.array(win["time"], dtype=np.float32),
        "player_ids": np.array(player_ids),
        "player_team": p_team,
        "player_role": p_role,
    })
    for k in ("clock", "since_change"):
        arrays[k] = arrays[k].astype(np.float32)

    final_score = [sum(t == 0 for _, t in goals), sum(t == 1 for _, t in goals)]
    meta_score = getattr(md, "score", None)
    info = {
        "source": source, "match": str(match_id),
        "teams": {str(team_index[t.team_id]): t.name for t in md.teams},
        "pitch": [float(md.pitch_dimensions.pitch_length or DEFAULT_PITCH[0]),
                  float(md.pitch_dimensions.pitch_width or DEFAULT_PITCH[1])],
        "ball_in_play_frames": n_alive,
        "windows": len(win["frame"]),
        "transition_windows": int(np.sum(win["transition"])),
        "sequences": seq_id + 1,
        "frames_5hz": n_frames5,
        "players_tracked": int(P),
        "home_rotated_by_period": home_flip,
        "score_from_events": final_score,
        "score_metadata": [meta_score.home, meta_score.away] if meta_score else None,
        "unknown_role_players": int(((p_role == 0) & tracked.any(0)).sum()),
        **event_info,
        "seconds": round(time.time() - t_start, 1),
    }
    return arrays, info


# --------------------------------------------------------------------------- normalization
def normalization_stats(processed: Path, splits: dict = SPLITS, version: int = 1) -> dict:
    """Mean/std of load and context features over the training matches (proposal step 6).

    Version 2 ignores NaN load (SkillCorner distance and high-speed running are not stored).
    """
    loads, ctx = [], []
    for key in splits["train"]:
        a = np.load(processed / f"{key}.npz")
        players = ~np.isnan(a["pos"][:, :2 * N_PER_TEAM, 0])
        loads.append(a["load"][players])
        f = a["win_frame"] + T_OBS_BY_VERSION[version] - 1
        poss = np.where(a["win_poss"] >= 0, a["win_poss"], 0)
        gd = (a["score"][f, 0].astype(int) - a["score"][f, 1]) * np.where(poss == 0, 1, -1)
        ctx.append(np.stack([a["clock"][f], gd, a["since_change"][f]], axis=-1))
    loads, ctx = np.concatenate(loads), np.concatenate(ctx)
    if version >= 2:
        return {
            "load_mean": np.nanmean(loads, 0).tolist(), "load_std": np.nanstd(loads, 0).tolist(),
            "context_mean": ctx.mean(0).tolist(), "context_std": np.maximum(ctx.std(0), 1e-6).tolist(),
        }
    return {
        "load_mean": loads.mean(0).tolist(), "load_std": loads.std(0).tolist(),
        "context_mean": ctx.mean(0).tolist(), "context_std": np.maximum(ctx.std(0), 1e-6).tolist(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None,
                    help="default: processed (version 1), ../../dataset-expansion/v2 (version 2)")
    ap.add_argument("--version", type=int, default=1, choices=[1, 2, 3],
                    help="1: the original data (unchanged). 2: past-only velocities + SkillCorner (training only). "
                         "3: version 2 with 10 s of observed history (50 steps) instead of 4 s")
    ap.add_argument("--raw-dir", type=Path, default=None,
                    help="folder with already-downloaded raw files, e.g. ~/kloppy_cache")
    ap.add_argument("--only", nargs="*", default=None, help="subset, e.g. dfl_J03WMX metrica_1")
    ap.add_argument("--force", action="store_true", help="reprocess matches that already exist")
    args = ap.parse_args()
    raw_dir = args.raw_dir.expanduser() if args.raw_dir else None
    if args.out is None:
        args.out = (Path("processed") if args.version == 1 else
                    Path(__file__).resolve().parents[2] / "dataset-expansion" / f"v{args.version}")
    args.out.mkdir(parents=True, exist_ok=True)
    splits = SPLITS if args.version == 1 else SPLITS_V2

    jobs = [("dfl", m) for m in DFL_MATCHES] + [("metrica", g) for g in METRICA_MATCHES]
    if args.version >= 2:
        jobs += [("skillcorner", m) for m in SKILLCORNER_MATCHES]
    infos = {}
    info_path = args.out / "matches.json"
    if info_path.exists():
        infos = json.loads(info_path.read_text())
    for source, match_id in jobs:
        key = f"{source}_{match_id}"
        if args.only and key not in args.only:
            continue
        if (args.out / f"{key}.npz").exists() and key in infos and not args.force:
            print(f"{key}: already processed")
            continue
        print(f"{key}: processing ...", flush=True)
        arrays, info = process_match(source, match_id, raw_dir, version=args.version)
        np.savez_compressed(args.out / f"{key}.npz", **arrays)
        infos[key] = info
        info_path.write_text(json.dumps(infos, indent=2, default=_json_default))
        print(f"  {info['windows']} windows ({info['transition_windows']} transitions), "
              f"{info['ball_in_play_frames']} ball-in-play frames, {info['seconds']} s", flush=True)

    missing = [k for k in splits["train"] if not (args.out / f"{k}.npz").exists()]
    if missing:
        print(f"Training matches missing ({missing}); meta.json not written.")
        return
    meta = {
        "version": args.version,
        "raw_hz": RAW_HZ, "hz": HZ, "t_obs": T_OBS_BY_VERSION[args.version], "t_pred": T_PRED, "stride_s": STRIDE / HZ,
        "n_agents": N_AGENTS, "slots": {"home": [0, N_PER_TEAM - 1], "away": [N_PER_TEAM, 2 * N_PER_TEAM - 1],
                                        "ball": BALL},
        "position_scale_m": [52.5, 34.0], "velocity_scale_mps": 10.0, "hsr_speed_mps": HSR_SPEED,
        "max_speed_mps": {"player": MAX_SPEED_PLAYER, "ball": MAX_SPEED_BALL},
        "splits": splits, "roles": ROLES, "event_types": EVENT_TYPES,
        "node_features": NODE_FEATURES, "context_features": CONTEXT_FEATURES,
        "norm": normalization_stats(args.out, splits, args.version),
    }
    if args.version >= 2:
        meta["velocity"] = "backward difference over the last 0.08 s (25 Hz) or 0.1 s (10 Hz); never uses future positions"
        meta["raw_hz_by_source"] = {"dfl": RAW_HZ, "metrica": RAW_HZ, "skillcorner": SKILLCORNER_HZ}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote {args.out / 'meta.json'}")


if __name__ == "__main__":
    main()
