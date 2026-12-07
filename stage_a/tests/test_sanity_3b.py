"""בדיקות לרכיבי ספרינט 3b: מפענח נלמד, הצמדה אפינית, כלי הזיהוי והניתוב, לוח הזמנים ובדיקת עשן."""
import numpy as np
import torch

from stage_a import cheb_engine as E
from stage_a import models as M
from stage_a import sanity_eval_3b as S
from stage_a import train_sanity as T
from stage_a import train_sanity_3b as T3

D64 = torch.float64


def _small_polys(n: int, deg: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    c = torch.zeros(n, M.N + 1, dtype=D64)
    c[:, : deg + 1] = 0.3 * torch.randn(n, deg + 1, generator=g, dtype=D64) / torch.arange(1, deg + 2)
    return c


def test_learned_decoder_shape_params_and_no_analytic_shortcut():
    dec = M.LearnedDecoder()
    assert dec(torch.randn(5, 9)).shape == (5, 64)
    assert sum(p.numel() for p in dec.parameters()) == 26_048
    assert len(list(dec.buffers())) == 0
    probe = M.LearnedDecoder(width=512, depth=3)
    assert sum(p.numel() for p in probe.parameters()) == 563_264


def test_sanity3b_encoder_init_matches_3a_and_compose_not_clamped():
    torch.manual_seed(5)
    a = M.Sanity3a()
    torch.manual_seed(5)
    b = M.Sanity3b()
    for pa, pb in zip(a.encoder.parameters(), b.encoder.parameters()):
        assert torch.equal(pa, pb)
    assert isinstance(b.decoder, M.LearnedDecoder)
    z1 = torch.zeros(1, 9)
    z1[0, 8] = 0.98
    z2 = torch.zeros(1, 9)
    z2[0, 1] = 0.98
    assert torch.equal(b.compose(z1, z2), E.compose(z1, z2))
    assert (b.clamp.radius(b.encode(torch.randn(4, 64))) <= M.R_MAX + 1e-6).all()


def test_conj_affine_is_z2_at_minus_one_and_round_trips():
    c = _small_polys(20, 8, 0)
    assert torch.allclose(E.conj_affine(c, -1.0, 0.0), E.conj_z2(c), atol=1e-14)
    a, b = 1.07, -0.03
    back = E.conj_affine(E.conj_affine(c, a, b), 1.0 / a, -b / a)
    assert torch.allclose(back, c, atol=1e-12)
    e1 = torch.zeros(1, M.N + 1, dtype=D64)
    e1[0, 1] = 1.0
    assert torch.allclose(E.conj_affine(e1, a, b), e1, atol=1e-14)


def test_conj_affine_is_homomorphism_when_composition_is_exact():
    f, g = _small_polys(30, 2, 1), _small_polys(30, 4, 2)      # deg(f∘g) = 8: ללא קיטוע
    a, b = 0.93, 0.05
    lhs = E.compose(E.conj_affine(f, a, b), E.conj_affine(g, a, b))
    rhs = E.conj_affine(E.compose(f, g), a, b)
    assert torch.allclose(lhs, rhs, atol=1e-12)


def test_alignment_tools_recover_known_symmetries():
    src = _small_polys(400, 8, 3).numpy()
    assert S.global_z2(src, S.conj_np(src))["use_conj"]
    assert not S.global_z2(src, src)["use_conj"]
    fit = S.fit_affine(src, S.affine_np(src, 1.04, -0.02))
    assert abs(fit["a"] - 1.04) < 1e-6 and abs(fit["b"] + 0.02) < 1e-6
    assert fit["resid"]["max"] < 1e-12
    fit_neg = S.fit_affine(src, S.affine_np(src, -0.97, 0.01))
    assert abs(fit_neg["a"] + 0.97) < 1e-6
    rot = np.random.default_rng(4).standard_normal((9, 9))
    assert S.linear_recoverability(src @ rot + 0.3, src)["R2"] > 1 - 1e-10


def test_routing_quotient_is_one_for_the_analytic_decoder():
    torch.manual_seed(6)
    zs = [torch.tensor(_small_polys(50, 8, 10 + t).numpy(), dtype=torch.float32) for t in range(4)]
    zk = [E.rollout(zs[:k]) + 0.01 * torch.randn(50, 9) for k in range(1, 5)]

    class FakeTest:
        xk = [S.analytic_decode(z) for z in zk]

    m, _ = S.chain_metrics_3b(zs, zk, FakeTest, S.analytic_decode)
    for k in (2, 3, 4):
        q = m[k]["routing"]["quotient"]
        assert abs(q["p10"] - 1) < 1e-5 and abs(q["p90"] - 1) < 1e-5


def test_jacobian_norms_on_affine_outer_maps():
    outer = torch.zeros(3, 9)
    outer[:, 1] = torch.tensor([1.0, 0.5, -0.8])               # x, ‏0.5x, ‏−0.8x
    inner = torch.tensor(_small_polys(3, 8, 7).numpy(), dtype=torch.float32)
    ji, jo = S.jacobian_norms(outer, inner)
    assert np.allclose(ji, [1.0, 0.5, 0.8], atol=1e-6)
    assert (jo > 0).all()


def test_lr_factor_schedule():
    cfg = T3.Config3b(steps=1000)
    assert T.lr_factor(10, None, cfg) == 1.0
    f = [T.lr_factor(s, 200, cfg) for s in range(200, 1000)]
    assert abs(f[0] - 1.0) < 1e-12
    assert all(x >= y for x, y in zip(f, f[1:]))
    assert abs(T.lr_factor(1000, 200, cfg) - cfg.eta_min_frac) < 1e-12


def test_train_3b_smoke_with_probe():
    cfg = T3.Config3b(steps=60, batch=32, warmup_min=20, warmup_window=10, warmup_max=30, ramp=10,
                      eval_every=10, log_every=10, probe_steps=20, probe_batch=64, probe_eval_every=5,
                      probe_width=32)
    train, val = T.make_pairs(256, seed=7), T.make_pairs(64, seed=8)
    norms = T.make_norms(train, cfg.var_floor_frac)
    model, hist = T.train_one(cfg, seed=0, train=train, val=val, norms=norms, verbose=False)
    assert isinstance(model, M.Sanity3b)
    sw = hist["switch_step"]
    assert sw is not None and sw <= 30
    lr = hist["step_log"]["lr"]
    assert np.allclose(lr[:sw], cfg.lr)
    assert (np.diff(lr[sw:]) <= 1e-15).all() and lr[-1] < cfg.lr
    w = hist["step_log"]["w"]
    assert w[sw - 1] == 0 and w[-1] == 1.0
    before = {k: v.clone() for k, v in model.state_dict().items()}
    probe, ph = T3.train_probe(model, train, val, norms, cfg, seed=0, verbose=False)
    assert np.isfinite(ph["val_best"]) and ph["best_step"] is not None
    for k, v in model.state_dict().items():                    # E ו־C קפואים
        assert torch.equal(v, before[k])
