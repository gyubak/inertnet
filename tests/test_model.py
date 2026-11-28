"""Model: GRU equivalence (PLAN 4), future leak (PLAN 1), occlusion leak (PLAN 2),
detach (PLAN 5), Mamba reference vs mamba-ssm."""
import dataclasses

import numpy as np
import pytest
import torch

from inertnet import constants as C
from inertnet.data import dataset as D
from inertnet.data import occlusion, process
from inertnet.data.scenario import HEADING, LENGTH, VX, VY, X, Y, Z
from inertnet.model import encoders as E
from inertnet.model.inertnet import local_to_scene
from inertnet.train import losses as L

from conftest import TEST_SLOTS, collate, scene_of, tiny_model

ENCODERS = ["gru", "mamba"]
TRAJ_T = torch.arange(C.TRAJ_TRAIN_T0, C.TRAJ_TRAIN_T1 + 1)


# ---------------------------------------------------------------- PLAN 4 ---

@pytest.mark.parametrize("with_h0", [False, True])
def test_gru_cell_matches_nn_gru(with_h0):
    torch.manual_seed(0)
    ref = torch.nn.GRU(24, 32, batch_first=True)
    cell = E.GRULayer(24, 32)
    cell.load_from_nn_gru(ref)
    x = torch.randn(5, 40, 24)
    h0 = torch.randn(5, 32) if with_h0 else None
    y_ref, h_ref = ref(x, None if h0 is None else h0[None])
    y, z, h_last = cell(x, h0, return_gate=True, return_state=True)
    torch.testing.assert_close(y, y_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(h_last, h_ref[0], atol=1e-5, rtol=1e-5)
    # recorded gate is z of h_t = z*h_{t-1} + (1-z)*n (nn.GRU convention), channel mean
    W_iz, W_hz = ref.weight_ih_l0[32:64], ref.weight_hh_l0[32:64]
    b_iz, b_hz = ref.bias_ih_l0[32:64], ref.bias_hh_l0[32:64]
    h_prev = torch.cat([(h0 if h0 is not None else torch.zeros(5, 32))[:, None], y_ref[:, :-1]], 1)
    z_ref = torch.sigmoid(x @ W_iz.T + b_iz + h_prev @ W_hz.T + b_hz).mean(-1)
    torch.testing.assert_close(z, z_ref, atol=1e-5, rtol=1e-5)


def test_mamba_reference_retention_and_causality():
    torch.manual_seed(0)
    m = E.MambaLayer(16, d_state=4, d_conv=4, expand=2, backend="ref")
    x = torch.randn(3, 30, 16)
    y, ret = m(x, return_gate=True)
    torch.testing.assert_close(ret, m.retention(x))
    assert ((ret > 0) & (ret < 1)).all()
    x2 = x.clone()
    x2[:, 20:] = torch.randn_like(x2[:, 20:]) * 10
    y2 = m(x2)
    torch.testing.assert_close(y2[:, :20], y[:, :20])
    assert not torch.allclose(y2[:, 20:], y[:, 20:])


@pytest.mark.skipif(not (E.HAS_MAMBA_SSM and torch.cuda.is_available()), reason="mamba-ssm / CUDA not available")
def test_mamba_reference_matches_mamba_ssm():
    from mamba_ssm import Mamba
    torch.manual_seed(0)
    ref = Mamba(d_model=64, d_state=16, d_conv=4, expand=2).cuda()
    mine = E.MambaLayer(64, 16, 4, 2, backend="ref").cuda()
    mine.load_state_dict(ref.state_dict())
    fast = E.MambaLayer(64, 16, 4, 2, backend="fast").cuda()
    fast.load_state_dict(ref.state_dict())
    x = torch.randn(4, 91, 64, device="cuda")
    y_ref = ref(x)
    torch.testing.assert_close(mine(x), y_ref, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(fast(x), y_ref, atol=1e-5, rtol=1e-5)
    _, g_fast = fast(x, return_gate=True)
    _, g_ref = mine(x, return_gate=True)
    torch.testing.assert_close(g_fast, g_ref, atol=1e-5, rtol=1e-5)


def test_wrapper_identical_structure():
    g = tiny_model("gru").encoder
    m = tiny_model("mamba").encoder
    assert len(g.layers) == len(m.layers) and len(g.norms) == len(m.norms)
    assert all(isinstance(n, torch.nn.RMSNorm) for n in list(g.norms) + list(m.norms) + [g.norm_f, m.norm_f])


# ---------------------------------------------------------------- PLAN 1 ---

def _perturb_future_raw(raw, rng):
    r = raw.copy()
    f = slice(C.CURRENT_T + 1, None)
    r.states[:, f, :] += rng.normal(0, 30, r.states[:, f, :].shape)
    r.valid[:, f] = rng.random(r.valid[:, f].shape) < 0.7
    for t in range(C.CURRENT_T + 1, C.NUM_STEPS):
        r.signal_states[t] = rng.integers(0, 9, len(r.signal_states[t]))
    return r


@pytest.mark.parametrize("enc", ENCODERS)
def test_future_leak_model_is_causal(raws, enc):
    """PLAN 1 (model): with full-length input, changing every t>=11 input leaves
    all t<=10 outputs (GT Head, Traj Head at t=10, gates) unchanged."""
    model = tiny_model(enc)
    rng = np.random.default_rng(0)
    s1 = D.make_eval_sample(scene_of(raws[2]), "devloss")
    b1 = collate([s1])
    b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b1.items()}
    f = slice(C.CURRENT_T + 1, None)
    b2["inp_feat"][:, :, f] = torch.randn_like(b2["inp_feat"][:, :, f]) * 3
    b2["vis"][:, :, f] = torch.rand(b2["vis"][:, :, f].shape) < 0.5
    b2["map_signal"][:, f] = torch.randint(0, 10, b2["map_signal"][:, f].shape)
    t = torch.tensor([C.P1_T])
    with torch.no_grad():
        o1 = model(b1, t, return_gates=True)
        o2 = model(b2, t, return_gates=True)
    torch.testing.assert_close(o1["gt"][:, :, : C.P1_T + 1], o2["gt"][:, :, : C.P1_T + 1], atol=1e-6, rtol=0)
    torch.testing.assert_close(o1["gates"][:, :, : C.P1_T + 1], o2["gates"][:, :, : C.P1_T + 1], atol=1e-6, rtol=0)
    for k in ("traj_local", "mode_logits", "anchor"):
        torch.testing.assert_close(o1[k], o2[k], atol=1e-6, rtol=0)
    assert not torch.allclose(o1["gt"][:, :, C.P1_T + 1:], o2["gt"][:, :, C.P1_T + 1:])   # sensitivity


@pytest.mark.parametrize("enc", ENCODERS)
def test_future_leak_p1_pipeline(raws, enc):
    """PLAN 1 (pipeline): perturbing every t>=11 state/validity/signal in the raw
    scenario leaves the P1 model input and P1 outputs unchanged."""
    model = tiny_model(enc)
    rng = np.random.default_rng(1)
    for raw in raws[:3]:
        a = D.make_eval_sample(scene_of(raw), "p1")
        b = D.make_eval_sample(scene_of(_perturb_future_raw(raw, rng)), "p1")
        for k in D.MODEL_INPUT_KEYS:
            if k in a:
                np.testing.assert_array_equal(a[k], b[k], err_msg=k)
        ba, bb = collate([a]), collate([b])
        with torch.no_grad():
            oa, ob = model(ba, torch.tensor([C.P1_T])), model(bb, torch.tensor([C.P1_T]))
        for k in ("traj_local", "mode_logits", "anchor"):
            torch.testing.assert_close(oa[k], ob[k], atol=0, rtol=0)
        assert not np.array_equal(a["gt_pos"], b["gt_pos"])          # the GT did change


# ---------------------------------------------------------------- PLAN 2 ---

def _perturb_hidden_gt(raw, scene, occ, rng):
    """Change raw states at occluded (and naturally invalid) steps; validity untouched."""
    r = raw.copy()
    hidden = occ | ~scene.valid
    for k, ti in enumerate(scene.track_index):
        h = hidden[k]
        r.states[ti, h, :] += rng.normal(0, 20, r.states[ti, h, :].shape)
    return r


@pytest.mark.parametrize("enc", ENCODERS)
def test_occlusion_leak_training(raws, enc):
    """PLAN 2 (training occlusion): GT values at occluded steps cannot reach the model."""
    model = tiny_model(enc)
    rng = np.random.default_rng(3)
    raw = raws[4]
    sc = scene_of(raw)
    occ = occlusion.sample_train_occlusion(sc.valid, sc.is_sdc, np.random.default_rng(0))
    assert occ.any()
    sc2 = scene_of(_perturb_hidden_gt(raw, sc, occ, rng))
    np.testing.assert_array_equal(sc2.valid, sc.valid)
    s1 = D.build_sample(sc, occ, C.NUM_STEPS, sc.ttp_slots)
    s2 = D.build_sample(sc2, occ, C.NUM_STEPS, sc.ttp_slots)
    assert not np.array_equal(s1["gt_pos"], s2["gt_pos"])
    for k in D.MODEL_INPUT_KEYS:
        if k in s1:
            np.testing.assert_array_equal(s1[k], s2[k], err_msg=k)
    b1, b2 = collate([s1]), collate([s2])
    with torch.no_grad():
        o1, o2 = model(b1, TRAJ_T, return_gates=True), model(b2, TRAJ_T, return_gates=True)
    for k in ("gt", "gates", "traj_local", "mode_logits", "anchor"):
        torch.testing.assert_close(o1[k], o2[k], atol=0, rtol=0)


@pytest.mark.parametrize("enc", ENCODERS)
def test_occlusion_leak_p2(raws, enc):
    """PLAN 2 (P2): GT values inside the P2 gaps cannot reach the model; the
    anchor of every P2 target is the GT Head estimate."""
    model = tiny_model(enc)
    rng = np.random.default_rng(4)
    found = False
    for raw in raws:
        sc = scene_of(raw)
        tg, gaps, occ = occlusion.p2_occlusion(sc.scenario_id, sc.valid, sc.is_ttp, sc.is_sdc, sc.ttp_slots)
        if len(tg) == 0:
            continue
        found = True
        sc2 = scene_of(_perturb_hidden_gt(raw, sc, occ, rng))
        s1, s2 = D.make_eval_sample(sc, "p2"), D.make_eval_sample(sc2, "p2")
        for k in D.MODEL_INPUT_KEYS:
            if k in s1:
                np.testing.assert_array_equal(s1[k], s2[k], err_msg=k)
        b1, b2 = collate([s1]), collate([s2])
        t = torch.tensor([C.P2_T])
        with torch.no_grad():
            o1, o2 = model(b1, t), model(b2, t)
        for k in ("gt", "traj_local", "mode_logits", "anchor"):
            torch.testing.assert_close(o1[k], o2[k], atol=0, rtol=0)
        assert o1["anchor_is_est"][b1["pred_mask"]].all()
        est = o1["gt"][0, b1["pred_slots"][0], C.P2_T]
        torch.testing.assert_close(o1["anchor"][0, :, 0, :2], est[:, :2] * D.POS_SCALE)
        break
    assert found


# ---------------------------------------------------------------- PLAN 5 ---

def _occluded_anchor_batch(raws):
    for raw in raws:
        sc = scene_of(raw)
        occ = occlusion.sample_train_occlusion(sc.valid, sc.is_sdc, np.random.default_rng(0))
        s = D.build_sample(sc, occ, C.NUM_STEPS, sc.ttp_slots)
        hidden_starts = ~s["vis"][sc.ttp_slots][:, C.TRAJ_TRAIN_T0: C.TRAJ_TRAIN_T1 + 1]
        if hidden_starts.any():
            return collate([s])
    pytest.skip("no occluded anchor in the sample scenes")


@pytest.mark.parametrize("enc", ENCODERS)
def test_traj_loss_does_not_reach_gt_head(raws, enc):
    """PLAN 5: dL_traj/d(GT Head) == 0 although some anchors are GT Head estimates."""
    b = _occluded_anchor_batch(raws)
    for detach, expect_zero in ((True, True), (False, False)):
        model = tiny_model(enc, detach_anchor=detach).train()
        out = model(b, TRAJ_T)
        assert out["anchor_is_est"][b["pred_mask"]].any()
        terms = L.loss_terms(out, b)
        (terms["traj"][0] / terms["traj"][1]).backward()
        g = [p.grad for p in model.gt_head.parameters()]
        zero = all(x is None or torch.count_nonzero(x) == 0 for x in g)
        assert zero == expect_zero, f"detach={detach}"
        # the Traj Head and encoder do get gradient
        assert model.traj_head[0].weight.grad is not None and model.traj_head[0].weight.grad.abs().sum() > 0


# ------------------------------------------------------------- structure ---

@pytest.mark.parametrize("enc", ENCODERS)
def test_hidden_agents_excluded_from_keys(raws, enc):
    """A hidden slot's (zeroed) features cannot affect others: Cross-Attn drops it
    from key/value. Inject garbage into a hidden slot's feature row directly."""
    model = tiny_model(enc)
    s = D.make_eval_sample(scene_of(raws[0]), "p1")
    b1 = collate([s])
    b2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b1.items()}
    hidden = ~b2["vis"]
    b2["inp_feat"][hidden] = torch.randn_like(b2["inp_feat"][hidden]) * 5
    with torch.no_grad():
        o1, o2 = model(b1, torch.tensor([C.P1_T])), model(b2, torch.tensor([C.P1_T]))
    torch.testing.assert_close(o1["gt"], o2["gt"], atol=1e-6, rtol=0)


def test_local_scene_roundtrip():
    from inertnet.model.inertnet import scene_to_local
    g = torch.Generator().manual_seed(0)
    anchor = torch.randn(3, 4, 3, generator=g) * torch.tensor([20.0, 20.0, 3.0])
    xy = torch.randn(3, 4, 7, 2, generator=g) * 30
    loc = scene_to_local(xy, anchor)
    back = local_to_scene(loc[..., None, :, :], anchor)[..., 0, :, :]
    torch.testing.assert_close(back, xy, atol=1e-4, rtol=1e-4)


# ------------------------------------------------------- compile (CUDA) ---

@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("enc", ENCODERS)
def test_compiled_bf16_gradients_finite(source, enc):
    """Regression: an amax-based map max-pool gave NaN grads under torch.compile + bf16."""
    from inertnet.train import trainer as TR
    cfg = D.DataConfig(num_slots=TEST_SLOTS, slot_bucket=0)
    st = D.TrainStream(source, cfg, 8)
    b = D.to_device(TR._pad_pred(collate([st[k] for k in range(2)])), "cuda")
    torch.manual_seed(0)
    from inertnet.model.inertnet import InertNet, ModelConfig
    m = InertNet(ModelConfig(encoder=enc, d_model=32, n_layers=1, n_heads=4, mamba_backend="ref")).cuda().train()
    f = torch.compile(m)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = f(b, TR.TRAJ_T.cuda())
    loss, _ = L.total_loss(L.loss_terms(out, b))
    loss.backward()
    bad = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert torch.isfinite(loss) and not bad, bad


@pytest.mark.skipif(not (E.HAS_MAMBA_SSM and torch.cuda.is_available()), reason="mamba-ssm / CUDA not available")
def test_mamba_fast_and_reference_gradients_match():
    """The fused kernels and the reference give the same gradients (fp32), and the
    fused path runs under bf16 autocast."""
    torch.manual_seed(0)
    ref = E.MambaLayer(64, 16, 4, 2, backend="ref").cuda()
    fast = E.MambaLayer(64, 16, 4, 2, backend="fast").cuda()
    fast.load_state_dict(ref.state_dict())
    x = torch.randn(6, 91, 64, device="cuda")
    w = torch.randn(6, 91, 64, device="cuda")
    for m in (ref, fast):
        (m(x) * w).sum().backward()
    for (n, a), (_, b) in zip(ref.named_parameters(), fast.named_parameters()):
        torch.testing.assert_close(b.grad, a.grad, atol=2e-3, rtol=2e-3, msg=n)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = fast(x)
    y.float().sum().backward()
    assert torch.isfinite(y).all()
