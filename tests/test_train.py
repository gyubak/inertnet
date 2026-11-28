"""Training: lr schedule, WTA, loss normalisation under gradient
accumulation (6, memory rule), weight-decay groups, a short run with resume."""
import json
import math
import os

import numpy as np
import pytest
import torch

from inertnet import constants as C
from inertnet.data import dataset as D
from inertnet.train import losses as L
from inertnet.train import trainer as TR

from conftest import TEST_SLOTS, collate, tiny_model


def test_lr_schedule():
    base, W, T = 1e-3, 1000, 10000
    assert TR.lr_at(0, base, W, T) == pytest.approx(base / W)
    assert TR.lr_at(W - 1, base, W, T) == pytest.approx(base)
    assert TR.lr_at(W, base, W, T) == pytest.approx(base, rel=1e-5)
    mid = W + (T - W) // 2 - 1
    assert TR.lr_at(mid, base, W, T) == pytest.approx(base / 2, rel=1e-3)
    assert TR.lr_at(T - 1, base, W, T) == pytest.approx(0, abs=1e-12)
    lrs = [TR.lr_at(s, base, W, T) for s in range(W, T)]
    assert all(a >= b for a, b in zip(lrs, lrs[1:]))


def test_hard_wta_updates_only_the_best_mode(source):
    """k=1: L_traj's gradient reaches only the lowest-ADE mode of each prediction."""
    b = _train_batch(source, 1)
    m = tiny_model("gru")
    out = m(b, TR.TRAJ_T)
    traj = out["traj_local"]
    traj.retain_grad()
    terms = L.loss_terms(out, b)
    (terms["traj"][0] / terms["traj"][1]).backward()
    g = traj.grad.abs().sum((-1, -2))                         # [B,Q,E,K]
    _, _, _, ade, sel = L._traj_errors(out, b)
    best = ade.argmin(-1)
    nz = g > 0
    assert (nz.sum(-1)[sel] == 1).all()
    assert (nz.float().argmax(-1)[sel] == best[sel]).all()
    assert int(L.mode_wins(out, b).sum()) == int(sel.sum())


def test_weight_decay_groups():
    m = tiny_model("mamba")
    dec, nodec = TR.param_groups(m, 0.01)
    ids_nodec = {id(p) for p in nodec["params"]}
    for layer in m.encoder.layers:
        assert id(layer.A_log) in ids_nodec and id(layer.D) in ids_nodec
        assert id(layer.in_proj.weight) not in ids_nodec
    assert dec["weight_decay"] == 0.01 and nodec["weight_decay"] == 0.0


def _train_batch(source, n=4):
    cfg = D.DataConfig(num_slots=TEST_SLOTS, slot_bucket=0)
    st = D.TrainStream(source, cfg, 100)
    return TR._pad_pred(collate([st[k] for k in range(n)]))


def test_count_terms_matches_loss_terms(source):
    b = _train_batch(source)
    m = tiny_model("gru")
    with torch.no_grad():
        out = m(b, TR.TRAJ_T)
    terms = L.loss_terms(out, b)
    cnt = L.count_terms(b, TR.TRAJ_T)
    for k in cnt:
        assert int(terms[k][1]) == int(cnt[k]), k
    assert int(cnt["gt_occ"]) > 0 and int(cnt["traj"]) > 0


@pytest.mark.parametrize("enc", ["gru", "mamba"])
def test_grad_accumulation_equivalence(source, enc):
    """batch 4 == 2 x 2 accumulation == 1 x 4 accumulation (same grads)."""
    b = _train_batch(source)
    grads = {}
    for accum in (1, 2, 4):
        m = tiny_model(enc).train()
        opt = torch.optim.SGD(m.parameters(), lr=0.0)
        TR.train_step(m, m, opt, b, accum, torch.device("cpu"), bf16=False, grad_clip=1.0)
        grads[accum] = torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])
    torch.testing.assert_close(grads[2], grads[1], atol=1e-6, rtol=1e-4)
    torch.testing.assert_close(grads[4], grads[1], atol=1e-6, rtol=1e-4)


def test_gt_loss_split_visible_occluded(source):
    """L_gt = mean over visible-valid steps + mean over occluded-valid steps."""
    b = _train_batch(source, 2)
    m = tiny_model("gru")
    with torch.no_grad():
        out = m(b)
    terms = L.loss_terms(out, b)
    step = L.gt_step_loss(L.gt_physical(out["gt"]), L.gt_targets(b))
    valid = b["gt_valid"] & b["slot_mask"][..., None]
    occ = b["occ"] & valid
    torch.testing.assert_close(terms["gt_vis"][0] / terms["gt_vis"][1], step[valid & ~occ].mean())
    torch.testing.assert_close(terms["gt_occ"][0] / terms["gt_occ"][1], step[occ].mean())
    assert not occ[b["is_sdc"]].any()


def test_short_training_run_and_resume(shard, tmp_path):
    out = str(tmp_path / "run")
    base = dict(model="gru", train=[shard], dev=[shard], out=out, steps=6, warmup=2, lr=1e-3,
                batch=2, accum=2, compile=False, bf16=False, workers=0, log_every=1, save_every=3,
                num_slots=TEST_SLOTS, d_model=32, n_layers=2, index_cache=str(tmp_path / "idx"),
                dev_max_scenes=4, mamba_backend="ref", grad_clip=1.0)
    TR.train(TR.TrainConfig(**{**base, "stop_at": 3}))      # interrupted run
    ck = torch.load(os.path.join(out, "last.pt"), weights_only=False)
    assert ck["step"] == 3
    res = TR.train(TR.TrainConfig(**base))                    # resumes at step 3
    logs = [json.loads(l) for l in open(os.path.join(out, "log.jsonl"))]
    assert [r["step"] for r in logs] == [1, 2, 3, 4, 5, 6]
    assert all(math.isfinite(r["loss"]) for r in logs)
    assert logs[3]["lr"] == pytest.approx(TR.lr_at(3, 1e-3, 2, 6))
    assert math.isfinite(res["dev_loss"])
    # a straight 6-step run gives the same weights as 3 + resume 3
    out2 = str(tmp_path / "run2")
    TR.train(TR.TrainConfig(**{**base, "out": out2}))
    a = torch.load(os.path.join(out, "last.pt"), weights_only=False)["model"]
    b = torch.load(os.path.join(out2, "last.pt"), weights_only=False)["model"]
    for k in a:
        torch.testing.assert_close(a[k], b[k], atol=1e-6, rtol=1e-5)


def test_losses_in_physical_units(source):
    """A 1 m position error costs smooth_l1(1 m, beta=1) = 0.5 per coordinate, whatever the
    internal normalisation; a 1 m/s velocity error costs the same."""
    b = _train_batch(source, 1)
    tgt = L.gt_targets(b)
    pred = tgt.clone()
    pred[..., 0] += 1.0                                   # +1 m in x
    step = L.gt_step_loss(pred, tgt)
    valid = b["gt_valid"]
    torch.testing.assert_close(step[valid], torch.full_like(step[valid], 0.5 / 3))
    pred = tgt.clone()
    pred[..., 8] += 1.0                                   # +1 m/s in vx
    torch.testing.assert_close(L.gt_step_loss(pred, tgt)[valid], torch.full_like(step[valid], 0.5 / 2))
    # GT Head output is normalised; gt_physical undoes it exactly
    from inertnet.data.dataset import agent_features
    norm = torch.from_numpy(agent_features(b["gt_pos"][0].numpy(), b["gt_heading"][0].numpy(),
                                           b["gt_size"][0].numpy(), b["gt_vel"][0].numpy(),
                                           b["gt_valid"][0].numpy()))
    torch.testing.assert_close(L.gt_physical(norm)[b["gt_valid"][0]], tgt[0][b["gt_valid"][0]], atol=1e-4, rtol=1e-5)
