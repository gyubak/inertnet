"""Datasets: TFRecord shards -> model batches.

Scenes are parsed and processed on the fly (~20 ms/scene), so no cache is
needed. Randomness (rotation, training occlusion) is drawn from
``default_rng([seed, epoch, scene_index])``: the stream does not depend on the
number of DataLoader workers.

Modes
  train   : T=91, random rotation, 5.2 occlusion, pred slots = tracks_to_predict
  devloss : as train but no rotation and a fixed occlusion seed (pilot lr choice)
  p1      : input t=0..10, no occlusion, pred slots = tracks_to_predict
  p2      : input t=0..40, 5.3 occlusion, pred slots = P2 targets
"""
from __future__ import annotations

import dataclasses
import glob
import os
from dataclasses import dataclass

import numpy as np
import torch

from .. import constants as C
from . import occlusion, process, scenario, tfrecord

POS_SCALE = 50.0    # m
VEL_SCALE = 10.0    # m/s
SIZE_SCALE = 10.0   # m
AGENT_FEAT_DIM = 10  # pos(3) sin cos size(3) vel(2)


def list_shards(pattern_or_dir: str | list[str]) -> list[str]:
    if isinstance(pattern_or_dir, (list, tuple)):
        out = []
        for p in pattern_or_dir:
            out += list_shards(p)
        return out
    if os.path.isdir(pattern_or_dir):
        return sorted(glob.glob(os.path.join(pattern_or_dir, "*tfrecord*")))
    return sorted(p for p in glob.glob(pattern_or_dir) if not p.endswith(".offidx.json"))


class SceneSource:
    """Random access to scenarios across shards."""

    def __init__(self, shards: list[str], index_cache_dir: str | None = None):
        shards = [s for s in shards if not s.endswith(".offidx.json")]
        if not shards:
            raise FileNotFoundError("no TFRecord shards given")
        self.shards = shards
        self.items: list[tuple[int, int, int]] = []
        for si, path in enumerate(shards):
            for off, ln in tfrecord.load_offsets(path, index_cache_dir):
                self.items.append((si, off, ln))
        self._fh: dict[int, object] = {}
        self._pid = None

    def __len__(self):
        return len(self.items)

    def raw(self, i: int) -> scenario.RawScenario:
        if self._pid != os.getpid():   # fresh handles in each worker process
            self._fh, self._pid = {}, os.getpid()
        si, off, ln = self.items[i]
        fh = self._fh.get(si)
        if fh is None:
            fh = self._fh[si] = open(self.shards[si], "rb")
        return scenario.parse_scenario(tfrecord.read_record(self.shards[si], off, ln, fh))

    def __getstate__(self):
        d = dict(self.__dict__)
        d["_fh"], d["_pid"] = {}, None
        return d


def rotate_scene(scene: process.Scene, theta: float) -> process.Scene:
    """Rotate the whole scene about the origin by theta (training augmentation, 4.3)."""
    c, s = np.float32(np.cos(theta)), np.float32(np.sin(theta))
    R = np.array([[c, -s], [s, c]], np.float32)
    pos = scene.pos.copy()
    pos[..., :2] = pos[..., :2] @ R.T
    vel = scene.vel @ R.T
    heading = process.wrap_angle(scene.heading + np.float32(theta)).astype(np.float32)
    for a in (pos, vel, heading):
        a[~scene.valid] = 0.0
    seg_pts = scene.seg_pts @ R.T
    seg_dir = scene.seg_dir @ R.T
    seg_pts[~scene.seg_pt_mask] = 0.0
    seg_dir[~scene.seg_pt_mask] = 0.0
    return dataclasses.replace(scene, pos=pos, vel=vel, heading=heading,
                               seg_pts=seg_pts, seg_dir=seg_dir)


def agent_features(pos, heading, size, vel, mask) -> np.ndarray:
    """[A, T, 10] normalised agent features, zero where mask is False."""
    f = np.concatenate([
        pos / POS_SCALE, np.sin(heading)[..., None], np.cos(heading)[..., None],
        size / SIZE_SCALE, vel / VEL_SCALE], -1).astype(np.float32)
    f[~mask] = 0.0
    return f


def build_sample(scene: process.Scene, occ: np.ndarray, t_in: int,
                 pred_slots: np.ndarray, extra: dict | None = None) -> dict:
    """Numpy sample. Model inputs come only from ``vis = valid & ~occ`` (t < t_in)."""
    vis = scene.valid & ~occ
    vis_in = vis[:, :t_in]
    s = {
        # ---- model inputs (visible data only)
        "inp_feat": agent_features(scene.pos[:, :t_in], scene.heading[:, :t_in],
                                   scene.size[:, :t_in], scene.vel[:, :t_in], vis_in),
        "vis": vis_in,
        "agent_type": scene.agent_type,
        "map_feat": np.concatenate([scene.seg_pts / POS_SCALE, scene.seg_dir], -1).astype(np.float32),
        "map_pt_mask": scene.seg_pt_mask,
        "map_kind": scene.seg_kind,
        "map_subtype": scene.seg_subtype,
        "map_signal": scene.seg_signal[:t_in],
        "pred_slots": pred_slots.astype(np.int64),
        # ---- targets / bookkeeping (never fed to the model)
        "gt_pos": scene.pos, "gt_heading": scene.heading, "gt_size": scene.size,
        "gt_vel": scene.vel, "gt_valid": scene.valid, "occ": occ & scene.valid,
        "is_sdc": scene.is_sdc,
        "track_id": scene.track_id,
        "scenario_id": scene.scenario_id,
    }
    if extra:
        s.update(extra)
    return s


@dataclass
class DataConfig:
    num_slots: int = C.MAX_SLOTS_CAP     # PREREG 4.3: max agents per training scene, cap 300
    slot_bucket: int = 32                # pad the slot axis per batch to a multiple of this
    max_map_tokens: int = C.MAX_MAP_TOKENS
    seed: int = 0
    rotate: bool = True


class SceneDataset(torch.utils.data.Dataset):
    """Evaluation / dev-loss dataset: fixed order, no rotation."""

    def __init__(self, source: SceneSource, mode: str, cfg: DataConfig, indices=None,
                 devloss_seed: int = 12345):
        assert mode in ("devloss", "p1", "p2")
        self.src, self.mode, self.cfg = source, mode, cfg
        self.indices = np.arange(len(source)) if indices is None else np.asarray(indices)
        self.devloss_seed = devloss_seed

    def __len__(self):
        return len(self.indices)

    def scene(self, i: int) -> process.Scene:
        return process.process(self.src.raw(int(self.indices[i])), self.cfg.num_slots,
                               self.cfg.max_map_tokens)

    def __getitem__(self, i):
        return make_eval_sample(self.scene(i), self.mode, devloss_seed=self.devloss_seed,
                                scene_index=int(self.indices[i]))


def make_eval_sample(scene: process.Scene, mode: str, devloss_seed: int = 12345,
                     scene_index: int = 0, p2_seed: int = C.P2_SEED) -> dict:
    if mode == "p1":
        occ = np.zeros_like(scene.valid)
        return build_sample(scene, occ, C.P1_T + 1, scene.ttp_slots)
    if mode == "p2":
        targets, gaps, occ = occlusion.p2_occlusion(scene.scenario_id, scene.valid, scene.is_ttp,
                                                    scene.is_sdc, scene.ttp_slots, p2_seed)
        return build_sample(scene, occ, C.P2_T + 1, targets, {"gap_steps": gaps})
    if mode == "devloss":
        rng = np.random.default_rng([devloss_seed, scene_index])
        occ = occlusion.sample_train_occlusion(scene.valid, scene.is_sdc, rng)
        return build_sample(scene, occ, C.NUM_STEPS, scene.ttp_slots)
    raise ValueError(mode)


class TrainStream(torch.utils.data.Dataset):
    """Item k of an endless, seeded stream: epoch e = k // N, scene = perm_e[k % N]."""

    def __init__(self, source: SceneSource, cfg: DataConfig, num_items: int):
        self.src, self.cfg, self.num_items = source, cfg, num_items
        self._perm_epoch, self._perm = -1, None

    def __len__(self):
        return self.num_items

    def _scene_index(self, k: int) -> tuple[int, int]:
        N = len(self.src)
        e = k // N
        if e != self._perm_epoch:
            self._perm = np.random.default_rng([self.cfg.seed, e]).permutation(N)
            self._perm_epoch = e
        return e, int(self._perm[k % N])

    def __getitem__(self, k):
        e, idx = self._scene_index(int(k))
        rng = np.random.default_rng([self.cfg.seed, e, idx])
        scene = process.process(self.src.raw(idx), self.cfg.num_slots, self.cfg.max_map_tokens)
        theta = float(rng.uniform(-np.pi, np.pi)) if self.cfg.rotate else 0.0
        if theta != 0.0:
            scene = rotate_scene(scene, theta)
        occ = occlusion.sample_train_occlusion(scene.valid, scene.is_sdc, rng)
        return build_sample(scene, occ, C.NUM_STEPS, scene.ttp_slots,
                            {"scene_index": idx, "epoch": e})


# ------------------------------------------------------------------ collate ---

_AGENT_KEYS = ("inp_feat", "vis", "agent_type", "gt_pos", "gt_heading", "gt_size", "gt_vel",
               "gt_valid", "occ", "is_sdc", "track_id")
_MAP_KEYS = ("map_feat", "map_pt_mask", "map_kind", "map_subtype")


def _pad(arrs, axis_len, axis, fill=0):
    out = []
    for a in arrs:
        pad = [(0, 0)] * a.ndim
        pad[axis] = (0, axis_len - a.shape[axis])
        out.append(np.pad(a, pad, constant_values=fill))
    return np.stack(out)


def make_collate(cfg: DataConfig):
    def collate(samples: list[dict]) -> dict:
        A = max(len(s["agent_type"]) for s in samples)
        if cfg.slot_bucket > 0:
            A = min(cfg.num_slots, -(-A // cfg.slot_bucket) * cfg.slot_bucket)
        M = cfg.max_map_tokens
        Q = max(1, max(len(s["pred_slots"]) for s in samples))
        b = {}
        for k in _AGENT_KEYS:
            b[k] = torch.from_numpy(_pad([s[k] for s in samples], A, 0))
        b["slot_mask"] = torch.from_numpy(_pad([np.ones(len(s["agent_type"]), bool) for s in samples], A, 0))
        for k in _MAP_KEYS:
            b[k] = torch.from_numpy(_pad([s[k] for s in samples], M, 0))
        b["map_mask"] = torch.from_numpy(_pad([np.ones(len(s["map_kind"]), bool) for s in samples], M, 0))
        b["map_signal"] = torch.from_numpy(_pad([s["map_signal"] for s in samples], M, 1, fill=C.NO_SIGNAL))
        b["pred_slots"] = torch.from_numpy(_pad([s["pred_slots"] for s in samples], Q, 0))
        b["pred_mask"] = torch.from_numpy(_pad([np.ones(len(s["pred_slots"]), bool) for s in samples], Q, 0))
        if "gap_steps" in samples[0]:
            b["gap_steps"] = torch.from_numpy(_pad([s["gap_steps"] for s in samples], Q, 0))
        b["scenario_id"] = [s["scenario_id"] for s in samples]
        for k in ("scene_index", "epoch"):
            if k in samples[0]:
                b[k] = torch.tensor([s[k] for s in samples])
        return b
    return collate


MODEL_INPUT_KEYS = ("inp_feat", "vis", "agent_type", "slot_mask", "map_feat", "map_pt_mask",
                    "map_kind", "map_subtype", "map_mask", "map_signal", "pred_slots", "pred_mask")


def to_device(batch: dict, device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
