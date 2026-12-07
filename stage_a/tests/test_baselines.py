"""בדיקות לספרינט 4: ארבע האלגברות, החסמים, הוגנות הפרמטרים, FLOPs ודטרמיניזם על CUDA."""
import numpy as np
import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from stage_a import baselines as B
from stage_a import cheb_engine as E
from stage_a import models as M
from stage_a import train_sanity as T
from stage_a import train_sanity_3b_v2 as V2

CUDA = torch.cuda.is_available()


def _rand_mats(n, scale=1.0, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    return scale * torch.randn(n, 3, 3, generator=g, dtype=dtype)


# ---------- Matrix 3x3 ----------

def test_matrix_compose_associative_and_not_commutative():
    A, Bm, Cm = (_rand_mats(64, seed=s).flatten(-2) for s in (1, 2, 3))
    c = B.MatrixModel.compose
    left, right = c(c(A, Bm), Cm), c(A, c(Bm, Cm))
    assert (left - right).abs().max() < 1e-12                       # מדויק עד עיגול FP64
    assert (c(A, Bm) - c(Bm, A)).abs().max(1).values.min() > 1e-3   # לא קומוטטיבי על אף זוג
    # כיוון: compose(outer, inner) = outer∘inner, ו־rollout([z1, z2, z3]) = M3 @ M2 @ M1
    m = B.MatrixModel()
    r = B.rollout(m, [A, Bm, Cm])
    ref = Cm.unflatten(-1, (3, 3)) @ Bm.unflatten(-1, (3, 3)) @ A.unflatten(-1, (3, 3))
    assert torch.allclose(r, ref.flatten(-2), atol=1e-12)


def test_matrix_all_bracketings_agree():
    zs = [_rand_mats(32, scale=0.5, seed=s).flatten(-2) for s in range(4)]
    br = B.all_bracketings(B.MatrixModel(), zs)
    assert len(br) == 5                                             # Catalan(3)
    for _, v in br:
        assert (v - br[0][1]).abs().max() < 1e-13


@pytest.mark.parametrize("scale", [0.01, 0.5, 1.0, 3.0, 50.0])
def test_schatten_clamp_bounds_sigma_max(scale):
    Mx = _rand_mats(512, scale=scale, seed=7)
    out = B.SchattenClamp()(Mx)
    smax = torch.linalg.svdvals(out)[..., 0]
    assert (smax < B.R_MAX).all()
    assert (B.SchattenClamp.radius(out) <= B.R_MAX * (1 + 1e-12)).all()   # ברוויה: r_max עד עיגול
    if scale == 0.01:                                               # הרחק מהחסם: כמעט זהות
        assert torch.allclose(out, Mx, rtol=1e-6)


@pytest.mark.parametrize("which", ["random", "identity", "zero", "repeated"])
def test_schatten_clamp_gradcheck_fp64(which):
    Mx = {"random": _rand_mats(4, seed=3),
          "identity": torch.eye(3, dtype=torch.float64).expand(4, 3, 3).clone(),
          "zero": torch.zeros(4, 3, 3, dtype=torch.float64),
          "repeated": torch.diag(torch.tensor([0.9, 0.9, 0.2], dtype=torch.float64)).expand(4, 3, 3).clone()}[which]
    Mx.requires_grad_(True)
    clamp = B.SchattenClamp()
    assert torch.autograd.gradcheck(clamp, (Mx,), eps=1e-6, atol=1e-8)
    clamp(Mx).sum().backward()
    assert torch.isfinite(Mx.grad).all()
    # גם ב־FP32 על I_3: אין NaN
    I32 = torch.eye(3).expand(2, 3, 3).clone().requires_grad_(True)
    clamp(I32).square().sum().backward()
    assert torch.isfinite(I32.grad).all()


# ---------- L2 ----------

def test_l2_clamp_bound_and_gradcheck():
    z = torch.randn(256, 9, dtype=torch.float64) * 5
    assert (B.L2Clamp()(z).norm(dim=-1) < B.R_MAX).all()
    for z0 in (torch.randn(3, 9, dtype=torch.float64), torch.zeros(3, 9, dtype=torch.float64)):
        assert torch.autograd.gradcheck(B.L2Clamp(), (z0.requires_grad_(True),), eps=1e-6, atol=1e-8)


# ---------- המודלים ----------

def test_shapes_params_and_paired_init():
    x = torch.randn(5, 64)
    counts, encs, decs = {}, {}, {}
    for name in B.NAMES:
        torch.manual_seed(0)
        m = B.build(name)
        z = m.encode(x)
        assert z.shape == (5, 9) and m.compose(z, z).shape == (5, 9) and m.decode(z).shape == (5, 64)
        counts[name] = B.param_counts(m)
        encs[name] = torch.cat([p.flatten() for p in m.encoder.parameters()])
        decs[name] = torch.cat([p.flatten() for p in m.decoder.parameters()])
    totals = np.array([c["total"] for c in counts.values()])
    assert totals.max() / totals.min() <= 1.10                       # ±10%
    assert counts["matrix"]["composer"] == counts["additive"]["composer"] == counts["cheb"]["composer"] == 0
    assert counts["latent_mlp"]["composer"] == 18 * 64 + 64 + 64 * 64 + 64 + 64 * 9 + 9
    for name in B.NAMES:                                             # אותו אתחול לאותו זרע
        assert torch.equal(encs[name], encs["cheb"]) and torch.equal(decs[name], decs["cheb"])


def test_cheb_model_is_v2_and_reg():
    torch.manual_seed(1)
    a = B.ChebModel()
    torch.manual_seed(1)
    b = M.Sanity3bV2()
    x = torch.randn(7, 64)
    assert torch.equal(a.encode(x), b.encode(x))
    z = a.encode(x)
    assert torch.equal(a.compose(z, z), E.compose(z, z))
    assert torch.allclose(a.reg(z), (z.abs() * T.K2).sum(1).mean())
    gen = [v for _, v in B.all_bracketings(a, [z, z.flip(0), z.roll(1, 0)])]
    ref = [v for _, v in E.all_bracketings([z, z.flip(0), z.roll(1, 0)])]
    assert all(torch.equal(u, v) for u, v in zip(gen, ref))


def test_commutativity_profile():
    z1, z2 = torch.randn(16, 9) * 0.3, torch.randn(16, 9) * 0.3
    assert torch.equal(B.AdditiveModel.compose(z1, z2), B.AdditiveModel.compose(z2, z1))
    torch.manual_seed(0)
    mlp = B.LatentMLPModel()
    with torch.no_grad():
        assert (mlp.compose(z1, z2) - mlp.compose(z2, z1)).abs().max() > 1e-4


def test_compose_flops_match_flop_counter():
    z = torch.randn(1, 9) * 0.3
    torch.manual_seed(0)
    for name in ("cheb", "matrix", "latent_mlp"):
        m = B.build(name)
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            m.compose(z, z)
        assert fc.get_total_flops() == B.compose_flops(name)["matmul"], name
    assert B.compose_flops("cheb")["total"] == 1332 + 1304
    assert B.compose_flops("additive")["total"] == 9


# ---------- אימון ----------

def _tiny_cfg(name, device="cpu"):
    return V2.Config3bV2(model=name, device=device, steps=40, batch=32, warmup_fixed=10, ramp=10,
                         eval_every=10, log_every=10,
                         lam_reg=1e-3 if name == "cheb" else 0.0)


@pytest.mark.parametrize("name", B.NAMES)
def test_training_runs_for_every_model(name):
    train, val = T.make_pairs(256, seed=7), T.make_pairs(64, seed=8)
    norms = T.make_norms(train, 0.5, floor="trace")
    model, hist = T.train_one(_tiny_cfg(name), seed=0, train=train, val=val, norms=norms, verbose=False)
    assert isinstance(model, B._CLASSES[name])
    assert hist["switch_step"] == 10 and hist["best_step"] is not None
    assert np.isfinite(hist["step_log"]["rec"]).all() and np.isfinite(hist["step_log"]["eq"]).all()


@pytest.mark.skipif(not CUDA, reason="no CUDA")
@pytest.mark.parametrize("name", B.NAMES)
def test_cuda_training_is_deterministic(name):
    from stage_a import set_precision_policy
    set_precision_policy()
    train, val = T.make_pairs(256, seed=7), T.make_pairs(64, seed=8)
    norms = T.make_norms(train, 0.5, floor="trace")
    outs = []
    for _ in range(2):
        model, hist = T.train_one(_tiny_cfg(name, "cuda"), seed=3, train=train, val=val, norms=norms,
                                  verbose=False)
        assert next(model.parameters()).is_cuda
        outs.append((torch.cat([p.detach().flatten().cpu() for p in model.parameters()]), hist["step_log"]["eq"]))
    assert torch.equal(outs[0][0], outs[1][0])                      # ביט־לביט
    assert np.array_equal(outs[0][1], outs[1][1])
