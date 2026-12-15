"""PyTorch loader for the processed windows (the data interface fixed in Week 1).

    from soccer_dataset import SoccerWindows, make_loader, carry_over_batches

    train = SoccerWindows("processed", "train", augment=True)
    loader = make_loader(train, batch_size=64, shuffle=True)
    batch = next(iter(loader))
    batch["x_obs"].shape   # torch.Size([64, 20, 23, 9])

Every window is 8 s at 5 Hz: T_OBS = 20 observed steps, then T_PRED = 20 forecast steps
(data version 3: 50 observed steps, 10 s; the dataset's `t_obs` / `t_pred` hold the values).
Agents are always in 23 fixed slots: 0-10 home players, 11-21 away players, 22 ball.
Slots stay the same for every window of one ball-in-play sequence, so carried-over agent
states line up. Each item is a dict (B = batch, N = 23):

  x_obs         float (B, 20, N, 9)  node features, normalized (order in NODE_FEATURES)
  mask_obs      bool  (B, 20, N)     agent tracked at that observed step
  obs_pos       float (B, 20, N, 2)  observed positions in metres (same frame as targets)
  y_fut         float (B, 20, N, 2)  future positions in metres: the regression target
  mask_fut      bool  (B, 20, N)     target exists (use it to mask the loss)
  last_pos      float (B, N, 2)      position at the last observed step, metres
  agent_type    long  (B, N)         0 in possession, 1 out of possession, 2 ball
  team          long  (B, N)         0 home, 1 away, 2 ball (fixed by slot)
  role          long  (B, N)         0 unknown, 1 GK, 2 DEF, 3 MID, 4 FWD (ball: 0)
  context       float (B, 3)         standardized [match minute, goal difference for the
                                     team in possession, seconds since possession changed]
  last_event    long  (B,)           index into EVENT_TYPES (0 = none yet this half)
  last_event_by long  (B,)           0 unknown, 1 team in possession, 2 the other team
  is_transition bool  (B,)           phase label (proposal step 5)
  flipped       bool  (B,)           window rotated 180 deg so possession attacks +x
  flipped_y     bool  (B,)           y -> -y augmentation applied
  match, seq, k, window long (B,)    match index, carry-over sequence id, position of the
                                     window in its sequence, dataset index

Positions in metres are pitch-centred: x in about [-52.5, 52.5] towards the opponent goal
of the team in possession, y in about [-34, 34]. Without PyTorch installed, the same
items are available as NumPy arrays through `SoccerWindows.get_numpy(i)`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except ImportError:  # the NumPy interface still works
    torch = None
    Dataset = object

T_OBS, T_PRED, N = 20, 20, 23
BALL = N - 1
TEAM_OF_SLOT = np.array([0] * 11 + [1] * 11 + [2])
NODE_FEATURES = ["x", "y", "vx", "vy", "x_rel_ball", "y_rel_ball",
                 "minutes_on_pitch", "distance_covered", "high_speed_running"]
CONTEXT_FEATURES = ["match_minute", "goal_diff", "time_since_possession_change"]
EVENT_TYPES = ["none", "pass", "set_piece", "shot", "duel", "recovery", "ball_out", "foul", "other"]
ROLES = ["unknown", "goalkeeper", "defender", "midfielder", "forward"]


class SoccerWindows(Dataset):
    """All windows of one split ("train", "val", "test", "metrica") or a list of match keys.

    augment:   random y -> -y reflection with probability 0.5 (training only).
    mirror:    rotate each window so the team in possession attacks +x (proposal step 1).
               With False, the home team always attacks +x.
    role_mode: "full" uses provider roles (DFL only); "gk_only" keeps only goalkeepers, the
               role information both providers support (use it for the Metrica test, and
               for any model you want to evaluate on Metrica).
    extrapolated_inputs: data version 2 only, for sources with a `detected` flag (SkillCorner
               broadcast tracking). Targets (`mask_fut`) always keep only measured positions.
               True (default) feeds the provider's extrapolated positions of off-camera players
               as inputs, as DFL inputs are complete; False masks them in `mask_obs` too.
    """

    def __init__(self, root="processed", split="train", augment=False, mirror=True, role_mode="full",
                 extrapolated_inputs=True):
        self.root = Path(root)
        self.meta = json.loads((self.root / "meta.json").read_text())
        self.keys = self.meta["splits"][split] if isinstance(split, str) else list(split)
        self.augment, self.mirror, self.role_mode = augment, mirror, role_mode
        self.extrapolated_inputs = extrapolated_inputs
        norm = self.meta["norm"]
        self.load_mean = np.array(norm["load_mean"], dtype=np.float32)
        self.load_std = np.array(norm["load_std"], dtype=np.float32)
        self.ctx_mean = np.array(norm["context_mean"], dtype=np.float32)
        self.ctx_std = np.array(norm["context_std"], dtype=np.float32)
        self.pos_scale = np.array(self.meta["position_scale_m"], dtype=np.float32)
        # window lengths come from the data version (v1, v2: 20 + 20 steps; v3: 50 + 20)
        self.t_obs = int(self.meta.get("t_obs", T_OBS))
        self.t_pred = int(self.meta.get("t_pred", T_PRED))
        self.vel_scale = np.float32(self.meta["velocity_scale_mps"])

        self.data, index, seq_offset = [], [], 0
        for m, key in enumerate(self.keys):
            with np.load(self.root / f"{key}.npz") as z:
                a = {k: z[k] for k in z.files if k != "player_ids"}
            self.data.append(a)
            n = len(a["win_frame"])
            # sequence ids made unique across matches
            index.append(np.stack([np.full(n, m), np.arange(n), a["win_seq"] + seq_offset], axis=1))
            seq_offset += int(a["win_seq"].max()) + 1
        self.index = np.concatenate(index).astype(np.int64)  # (W, 3): match, window, sequence

    def __len__(self):
        return len(self.index)

    def sequences(self):
        """Dataset indices of each carry-over sequence, in time order."""
        order = np.lexsort((self.index[:, 1], self.index[:, 2]))
        cuts = np.flatnonzero(np.diff(self.index[order, 2])) + 1
        return np.split(order, cuts)

    def is_transition(self):
        """Phase label of every window, e.g. for a weighted sampler."""
        return np.array([self.data[m]["win_transition"][w] for m, w, _ in self.index])

    def get_numpy(self, i, flip_y=None):
        m, w, seq = (int(v) for v in self.index[i])
        T_OBS, T_PRED = self.t_obs, self.t_pred
        a = self.data[m]
        f0 = int(a["win_frame"][w])
        pos = a["pos"][f0:f0 + T_OBS + T_PRED].copy()   # (40, N, 2) metres, home attacks +x
        vel = a["vel"][f0:f0 + T_OBS + T_PRED].copy()
        mask = ~np.isnan(pos).any(-1)
        mask_obs, mask_fut = mask[:T_OBS], mask[T_OBS:]
        if "detected" in a:  # version 2, broadcast tracking: targets only where measured
            det = a["detected"][f0:f0 + T_OBS + T_PRED]
            mask_fut = mask_fut & det[T_OBS:]
            if not self.extrapolated_inputs:
                mask_obs = mask_obs & det[:T_OBS]
        poss = int(a["win_poss"][w])
        poss_team = poss if poss >= 0 else 0

        flipped = bool(self.mirror and poss_team == 1)
        if flipped:  # 180-degree rotation, so left and right stay left and right
            pos, vel = -pos, -vel
        if flip_y is None:
            flip_y = bool(self.augment and np.random.random() < 0.5)
        if flip_y:
            pos[..., 1] *= -1
            vel[..., 1] *= -1
        pos, vel = np.nan_to_num(pos), np.nan_to_num(vel)

        obs_pos, fut_pos = pos[:T_OBS], pos[T_OBS:]
        rel = obs_pos - obs_pos[:, BALL:BALL + 1]
        rel[:, BALL] = 0
        load = a["load"][f0:f0 + T_OBS]
        load = np.where(np.isnan(load), self.load_mean, load)  # v2: features a source lacks -> 0
        load = (load - self.load_mean) / self.load_std    # (20, 22, 3)
        load = np.concatenate([load, np.zeros((T_OBS, 1, 3), np.float32)], axis=1)
        x = np.concatenate([obs_pos / self.pos_scale, vel[:T_OBS] / self.vel_scale,
                            rel / self.pos_scale, load], axis=-1).astype(np.float32)
        x *= mask_obs[:, :, None]

        agent_type = np.where(TEAM_OF_SLOT == 2, 2, np.where(TEAM_OF_SLOT == poss_team, 0, 1))
        seg = int(a["win_seg"][w])
        role = np.zeros(N, dtype=np.int64)
        role[:BALL] = np.where(a["seg_gk"][seg], 1, 0) if self.role_mode == "gk_only" else a["seg_role"][seg]

        f_last = f0 + T_OBS - 1
        sign = 1 if poss_team == 0 else -1
        goal_diff = sign * (int(a["score"][f_last, 0]) - int(a["score"][f_last, 1]))
        ctx = np.array([a["clock"][f_last], goal_diff, a["since_change"][f_last]], dtype=np.float32)
        ev_team = int(a["last_event_team"][f_last])

        return {
            "x_obs": x,
            "mask_obs": mask_obs,
            "obs_pos": obs_pos.astype(np.float32),
            "y_fut": fut_pos.astype(np.float32),
            "mask_fut": mask_fut,
            "last_pos": obs_pos[-1].astype(np.float32),
            "agent_type": agent_type.astype(np.int64),
            "team": TEAM_OF_SLOT.astype(np.int64),
            "role": role,
            "context": ((ctx - self.ctx_mean) / self.ctx_std).astype(np.float32),
            "last_event": np.int64(a["last_event"][f_last]),
            "last_event_by": np.int64(0 if ev_team < 0 else (1 if ev_team == poss_team else 2)),
            "is_transition": np.bool_(a["win_transition"][w]),
            "flipped": np.bool_(flipped),
            "flipped_y": np.bool_(flip_y),
            "match": np.int64(m),
            "seq": np.int64(seq),
            "k": np.int64(a["win_k"][w]),
            "window": np.int64(i),
        }

    def __getitem__(self, i):
        item = self.get_numpy(i)
        return {k: torch.as_tensor(v) for k, v in item.items()} if torch is not None else item


def collate(items):
    """Stack a list of items into a batch (torch tensors if PyTorch is installed)."""
    batch = {k: np.stack([it[k] for it in items]) for k in items[0]}
    return {k: torch.from_numpy(v) for k, v in batch.items()} if torch is not None else batch


def make_loader(dataset, batch_size=64, shuffle=False, num_workers=0, **kw):
    """Shuffled batches of independent windows (every model except the carry-over variant)."""
    if torch is None:
        raise ImportError("make_loader needs PyTorch; use get_numpy() without it")
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, **kw)


def carry_over_batches(dataset, batch_size=64, shuffle=True, seed=0):
    """Batches for the carry-over variant: each sequence's windows arrive in time order.

    Each of the batch_size lanes plays whole sequences back to back. At step t, element b
    is the next window of lane b's current sequence, 1 s after the previous one. Yields
    (batch, reset, active):
      reset  (B,) bool: lane b just started a new sequence; re-initialize its state.
      active (B,) bool: False once lane b has run out of sequences (its element repeats an
                        earlier window; leave it out of the loss).
    The y-reflection augmentation is drawn once per sequence so it stays consistent.
    """
    rng = np.random.default_rng(seed)
    seqs = dataset.sequences()
    order = rng.permutation(len(seqs)) if shuffle else np.arange(len(seqs))
    lanes, load = [[] for _ in range(batch_size)], np.zeros(batch_size)
    for s in order:  # give each sequence to the least-loaded lane
        b = int(np.argmin(load))
        lanes[b].append(seqs[s])
        load[b] += len(seqs[s])
    steps = [[(int(i), j == 0, n) for n, seq in enumerate(lane) for j, i in enumerate(seq)] for lane in lanes]
    flips, last = {}, [None] * batch_size
    for t in range(int(load.max())):
        items, reset, active = [], [], []
        for b in range(batch_size):
            if t < len(steps[b]):
                i, new, n = steps[b][t]
                if (b, n) not in flips:
                    flips[(b, n)] = bool(dataset.augment and rng.random() < 0.5)
                last[b] = dataset.get_numpy(i, flip_y=flips[(b, n)])
                items.append(last[b])
                reset.append(new)
                active.append(True)
            else:
                items.append(last[b] if last[b] is not None else dataset.get_numpy(0, flip_y=False))
                reset.append(False)
                active.append(False)
        reset, active = np.array(reset), np.array(active)
        if torch is not None:
            reset, active = torch.from_numpy(reset), torch.from_numpy(active)
        yield collate(items), reset, active


def edge_features(pos, team, mask):
    """Pairwise edge features for the graph encoder (torch tensors).

    pos (..., N, 2), team (..., N), mask (..., N). Returns (..., N, N, 4) with
    [dx, dy, distance, same team] for the edge n -> m, where (dx, dy) = pos[m] - pos[n];
    the ball counts as its own team. Zero where either agent is missing.
    """
    d = pos.unsqueeze(-3) - pos.unsqueeze(-2)
    dist = d.norm(dim=-1, keepdim=True)
    same = (team.unsqueeze(-1) == team.unsqueeze(-2)).unsqueeze(-1).to(pos.dtype)
    valid = (mask.unsqueeze(-1) & mask.unsqueeze(-2)).unsqueeze(-1).to(pos.dtype)
    return torch.cat([d, dist, same], dim=-1) * valid
