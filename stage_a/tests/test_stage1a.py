"""שלב 1א׳, שלב 0: בדיקות העוגנים, זנב ההרכבה, ‏L_H1, מדד הסוג והתוויות (מפרט סעיף 5)."""
from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.polynomial import chebyshev as C

from stage_a import cheb_engine as E
from stage_a import data_gen as G
from stage_a import labels_1a as L
from stage_a import losses_1a as LS
from stage_a import metrics_type as MT
from stage_a import models as M
from stage_a import train_sanity as T

ROOT = Path(__file__).resolve().parents[2]
S4_DATA = ROOT / "results" / "sprint4" / "data"
D = torch.float64


def _first_kind(n: int) -> torch.Tensor:
    return torch.tensor(G.first_kind_nodes(n), dtype=D)


# ---------- 1. עוגנים ----------

def test_anchor_targets_are_the_exact_codes_of_the_samples():
    xs, z = LS.anchor_samples(D), LS.anchor_targets(D)
    V = torch.tensor(C.chebvander(G.UNIFORM64, M.N), dtype=D)
    assert torch.allclose(z @ V.T, xs, atol=1e-14, rtol=0)


def test_anchor_targets_are_reachable_through_conditioning_and_clamp():
    w = M.spectral_weights().to(D)
    clamp = M.SmoothRadialClamp().to(D)
    for z in LS.anchor_targets(D):
        z_pre, r, deriv = LS.clamp_preimage(z)
        z_raw = z_pre / w
        assert torch.isfinite(z_raw).all() and float(z_raw.norm()) < 10.0
        assert deriv >= 0.3
        assert torch.allclose(clamp(z_raw * w), z, atol=1e-6, rtol=0)


def test_anchors_are_z2_invariant():
    z = LS.anchor_targets(D)
    assert torch.equal(E.conj_z2(z), z)


def test_s0_is_blind_to_stretch_and_s1_is_not():
    s0, s1 = LS.anchor_targets(D)
    for a in (0.9, 1.1):
        assert float(((E.conj_affine(s0, a, 0.0) - s0) ** 2).sum()) < 1e-20
        assert float(((E.conj_affine(s1, a, 0.0) - s1) ** 2).sum()) > 1e-5
    for z in (s0, s1):
        assert float(((E.conj_affine(z, 1.0, 0.05) - z) ** 2).sum()) > 1e-5


def test_identity_anchor_loss_value_and_gradcheck_through_clamp():
    tgt = LS.anchor_targets(D)
    assert float(LS.identity_anchor_loss(tgt, tgt)) == 0.0
    w = M.spectral_weights().to(D)
    clamp = M.SmoothRadialClamp().to(D)
    torch.manual_seed(0)
    z_raw = (torch.randn(2, M.N + 1, dtype=D) * 0.3).requires_grad_()
    assert torch.autograd.gradcheck(lambda zr: LS.identity_anchor_loss(clamp(zr * w), tgt), (z_raw,))


# ---------- 2. זנב ההרכבה ----------

def test_tail_blind_mode_37_vs_65_nodes():
    for n, t37_expected, pair_expected in ((37, 0.0, 0.0), (65, 0.5, 1.0)):
        theta = torch.arccos(_first_kind(n))
        t37 = torch.cos(37 * theta)
        pair = torch.cos(36 * theta) + torch.cos(38 * theta)
        assert abs(float(LS.tail_from_values(t37, n)) - t37_expected) < 1e-12
        assert abs(float(LS.tail_from_values(pair, n)) - pair_expected) < 1e-12


def test_tail_is_zero_when_one_map_is_affine():
    torch.manual_seed(1)
    f = torch.randn(16, M.N + 1, dtype=D) * 0.2
    aff = torch.zeros(16, M.N + 1, dtype=D)
    aff[:, 0], aff[:, 1] = torch.randn(16, dtype=D) * 0.1, torch.randn(16, dtype=D) * 0.5
    assert float(LS.composition_tail(f, aff).max()) < 1e-28
    assert float(LS.composition_tail(aff, f).max()) < 1e-28


def test_tail_on_65_nodes_equals_weighted_tail_energy():
    rng = np.random.default_rng(2)
    f, g = rng.normal(size=(8, M.N + 1)) * 0.3, rng.normal(size=(8, M.N + 1)) * 0.3
    x = G.first_kind_nodes(130)                                   # מדויק עד דרגה 129
    inner = C.chebval(x, g.T)                                     # [8, 130]
    full = G.cheb_coeffs_from_values(C.chebval(inner, f.T[:, :, None], tensor=False))
    want = (full[:, M.N + 1:65] ** 2).sum(1) / 2.0
    got = LS.composition_tail(torch.tensor(f), torch.tensor(g), 65).numpy()
    assert np.allclose(got, want, rtol=1e-10, atol=1e-16)


def test_tail_gradcheck():
    torch.manual_seed(3)
    f = (torch.randn(3, M.N + 1, dtype=D) * 0.3).requires_grad_()
    g = (torch.randn(3, M.N + 1, dtype=D) * 0.3).requires_grad_()
    assert torch.autograd.gradcheck(lambda a, b: LS.composition_tail_loss(a, b, 65), (f, g))
    assert torch.autograd.gradcheck(lambda a, b: LS.composition_tail_loss(a, b, 37), (f, g))


# ---------- 3. ‏L_H1 ----------

def test_slope_loss_gradcheck():
    torch.manual_seed(4)
    y = torch.randn(4, 64, dtype=D)
    y_hat = (y + 0.1 * torch.randn(4, 64, dtype=D)).requires_grad_()
    assert torch.autograd.gradcheck(lambda yh: LS.slope_loss(yh, y), (y_hat,))


@pytest.mark.parametrize("gamma", [0.1, 0.3])
def test_h1_penalizes_flattening_a_fold_more_than_l2(gamma):
    t = torch.tensor(G.UNIFORM64, dtype=D)
    y = 0.8 * torch.sin(3.0 * t + 0.4)
    m = y.mean()
    var = ((y - m) ** 2).mean()
    flat = m + 0.7 * (y - m)
    offset = y + 0.3 * torch.sqrt(var)
    l2_flat, l2_off = ((flat - y) ** 2).mean() / var, ((offset - y) ** 2).mean() / var
    assert abs(float(l2_flat - l2_off)) < 1e-12
    h1_flat = l2_flat + gamma * LS.slope_loss(flat[None], y[None])
    h1_off = l2_off + gamma * LS.slope_loss(offset[None], y[None])
    assert float(h1_flat / h1_off) >= 1.0 + gamma / 2


# ---------- 4. מדד הסוג ----------

def test_extrema_count_ramp_sine_and_noise():
    t = G.UNIFORM64
    assert MT.extrema_count(0.8 * t) == 0
    assert MT.extrema_count(0.8 * np.sin(3.0 * t)) == 2
    rng = np.random.default_rng(5)
    flat_noise = 0.5 + rng.uniform(-2e-4, 2e-4, size=64)          # |dy| < 1e-3
    assert MT.extrema_count(flat_noise) == 0
    assert MT.extrema_count(np.stack([0.8 * t, np.sin(3.0 * t)])).tolist() == [0, 2]


def test_type_stats_and_amplitude_ratio():
    t = G.UNIFORM64
    y = np.stack([0.8 * t, 0.8 * np.sin(3.0 * t)])
    y_hat = np.stack([0.8 * t, 0.4 * np.sin(3.0 * t)])
    ts = MT.type_stats(y, y_hat)
    assert ts["preserved"].tolist() == [True, True]
    assert np.allclose(ts["amp_ratio"], [1.0, 0.5])
    flat = np.stack([0.8 * t, 0.05 * t])                          # הקיפול נמחק
    assert MT.type_stats(y, flat)["preserved"].tolist() == [True, False]


def test_summarize_and_family_breakdown():
    t = G.UNIFORM64
    y = np.stack([0.8 * t, 0.8 * np.sin(3.0 * t), 0.7 * t])
    y_hat = np.stack([0.8 * t, 0.05 * t, -0.7 * np.sin(4.0 * t)])
    fams = np.array([["A", "C", "D"]])
    groups = MT.chain_groups(fams, 1)
    s = MT.summarize_type(MT.type_stats(y, y_hat), groups)
    assert s["A"]["type_preserved"] == 1.0 and s["C"]["extrema_preserved"] == 0.0
    assert s["D"]["monotone_kept"] == 0.0 and s["B"]["n"] == 0
    fams2 = np.array([["A", "C", "B"], ["C", "C", "B"]])
    g2 = MT.chain_groups(fams2, 2)
    assert g2["with_C"].tolist() == [True, True, False] and g2["CoC"].tolist() == [False, True, False]
    q = MT.group_quantiles(np.array([1.0, 2.0, 3.0]), g2)
    assert q["with_C"]["p50"] == 1.5 and q["monotone_only"]["p50"] == 3.0


# ---------- 5. תוויות ----------

@pytest.mark.skipif(not (S4_DATA / "pairs.npz").exists(), reason="sprint 4 data cache not present")
def test_regenerated_val_bank_matches_stored_pairs():
    fams, xs = L.bank_labels(**L.VAL)
    pairs = np.load(S4_DATA / "pairs.npz")
    assert L.check_against(xs, [pairs["val_x1"], pairs["val_x2"]]) == 0.0
    assert set(np.unique(fams)) == set(MT.FAMILIES)


# ---------- 6. שלב 1a-v2: ‏L_hp ותזמון (מפרט v2, סעיף 3.4) ----------

def test_high_pass_gradient_is_exactly_zero_below_degree_6():
    torch.manual_seed(6)
    z = (torch.randn(5, M.N + 1, dtype=D) * 0.3).requires_grad_()
    LS.high_pass_loss(z).backward()
    g = z.grad
    assert torch.equal(g[:, :6], torch.zeros_like(g[:, :6]))
    k = torch.tensor([6.0, 7.0, 8.0], dtype=D)
    assert torch.allclose(g[:, 6:], 2 * k ** 2 * z.detach()[:, 6:] / z.shape[0], rtol=1e-12, atol=0)
    assert bool((g[:, 6:].abs() > 0).all())


def test_high_pass_value_and_gradcheck():
    z = torch.zeros(2, M.N + 1, dtype=D)
    z[0, 6], z[1, 8] = 0.1, -0.2
    assert abs(float(LS.high_pass_loss(z)) - (36 * 0.01 + 64 * 0.04) / 2) < 1e-15
    torch.manual_seed(7)
    zz = (torch.randn(4, M.N + 1, dtype=D) * 0.3).requires_grad_()
    assert torch.autograd.gradcheck(LS.high_pass_loss, (zz,))


def test_schedule_v2_milestones():
    S = LS.schedule_v2
    for s in (0, 250, 499):
        assert S(s) == {"w": 0.0, "gamma_h1": 0.0}
    assert S(1000)["gamma_h1"] == 0.0 and S(1000)["w"] < 1.0
    assert S(2000)["w"] == 1.0 and abs(S(2000)["gamma_h1"] - 0.15) < 1e-15
    assert S(3000)["gamma_h1"] == 0.3 and S(29_999)["gamma_h1"] == 0.3
    for s in range(0, 2100, 7):                                   # אותה נוסחה כמו ב־`train_one`, switch = 500
        assert S(s)["w"] == (0.0 if s < 500 else min(1.0, (s - 500 + 1) / 1500))


def _toy_v2():
    from stage_a import train_stage1a_v2 as TV2
    cfg = TV2.base_config(device="cpu")
    torch.manual_seed(8)
    model = T.build_model(cfg)
    gen = torch.Generator().manual_seed(9)
    x = lambda: torch.rand(8, 64, generator=gen) * 1.6 - 0.8      # noqa: E731
    return TV2, cfg, model, T.PairSet(x(), x(), x()), T.Norms(var_x=1.0, var_x12=1.0, gamma=None)


def test_v2_warmup_loss_is_rec_id_hp_and_variance_only():
    TV2, cfg, model, b, norms = _toy_v2()
    assert cfg.lam_id == 3.0 and cfg.lam_tail == 0.0 and cfg.gamma_h1 == 0.3 and cfg.lam_hp > 0
    TV2.reset_step_counter()
    total, parts = TV2.compute_losses_v2(model, b, norms, 0.0, cfg)
    assert float(parts["gamma"]) == 0.0 and float(parts["id"]) > 0 and float(parts["hp"]) > 0
    expect = parts["rec"] + cfg.lam_id * parts["id"] + cfg.lam_hp * parts["hp"] + cfg.lam_var * parts["var"]
    assert abs(float(total.detach()) - float(expect)) <= 1e-6 * float(expect)


def test_v2_h1_is_on_after_step_1000():
    TV2, cfg, model, b, norms = _toy_v2()
    TV2._STEP[0] = 2000
    _, parts = TV2.compute_losses_v2(model, b, norms, 1.0, cfg)
    assert abs(float(parts["gamma"]) - 0.15) < 1e-7
    assert float(parts["slope_rec"]) > 0 and float(parts["slope_comp"]) > 0


def test_v2_step_counter_cross_checks_w_and_skips_validation():
    TV2, cfg, model, b, norms = _toy_v2()
    TV2.reset_step_counter()
    TV2.compute_losses_v2(model, b, norms, 0.0, cfg)
    with torch.no_grad():
        TV2.compute_losses_v2(model, b, norms, 1.0, cfg)
    assert TV2.steps_counted() == 1
    with pytest.raises(RuntimeError, match="out of sync"):
        TV2.compute_losses_v2(model, b, norms, 0.5, cfg)          # צעד 1 מצפה ל־ w = 0
