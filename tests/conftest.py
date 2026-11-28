import glob
import os

import numpy as np
import pytest
import torch

from inertnet.data import dataset as D
from inertnet.data import process, scenario, tfrecord
from inertnet.model.inertnet import InertNet, ModelConfig

DATA = os.environ.get("INERTNET_DATA", "/root/dataset/womd/splits/train")
TEST_SLOTS = 16   # small slot cap keeps CPU tests fast (the reference Mamba scan is O(N·E·S) per step)


def _shards():
    if os.path.isfile(DATA):
        return [DATA]
    return sorted(p for p in glob.glob(os.path.join(DATA, "**", "*tfrecord*"), recursive=True)
                  if not p.endswith(".offidx.json"))


@pytest.fixture(scope="session")
def shard():
    s = _shards()
    if not s:
        pytest.skip(f"no WOMD shard under {DATA}")
    return s[0]


@pytest.fixture(scope="session")
def raws(shard):
    """First 12 parsed scenarios of the shard."""
    out = []
    for i, rec in enumerate(tfrecord.iter_records(shard)):
        out.append(scenario.parse_scenario(rec))
        if len(out) >= 12:
            break
    return out


@pytest.fixture(scope="session")
def source(shard, tmp_path_factory):
    return D.SceneSource([shard], str(tmp_path_factory.mktemp("idx")))


def tiny_model(encoder: str, seed: int = 0, **kw) -> InertNet:
    torch.manual_seed(seed)
    cfg = ModelConfig(encoder=encoder, d_model=32, n_layers=2, n_heads=4, attn_backend="math",
                      mamba_backend="ref", **kw)
    return InertNet(cfg).eval()


def collate(samples, num_slots=TEST_SLOTS):
    return D.make_collate(D.DataConfig(num_slots=num_slots, slot_bucket=0))(samples)


def scene_of(raw, num_slots=TEST_SLOTS):
    return process.process(raw, cap=num_slots)


@pytest.fixture
def rng():
    return np.random.default_rng(0)
