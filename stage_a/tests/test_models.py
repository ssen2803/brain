"""בדיקות לרכיבי ספרינט 3a: הטלה רדיאלית חלקה, מפענח אנליטי, מקודד LSQ ומודל."""
import numpy as np
import torch
from numpy.polynomial import chebyshev as C

from stage_a import cheb_engine as E
from stage_a import data_gen as G
from stage_a import models as M

D64 = torch.float64


def dense_sup(z: torch.Tensor) -> np.ndarray:
    return np.abs(C.chebval(G.DENSE, z.detach().double().numpy().T)).max(-1)


def test_clamp_bound_and_large_inputs():
    torch.manual_seed(0)
    clamp = M.SmoothRadialClamp()
    z = torch.randn(512, 9) * torch.logspace(-2, 6, 512).unsqueeze(1)
    out = clamp(z)
    assert torch.isfinite(out).all()
    assert (clamp.radius(out) <= M.R_MAX + 1e-6).all()
    assert (dense_sup(out) <= M.R_MAX * 1.0013).all()     # רשת 257 מול הרשת הצפופה
    huge = clamp(torch.full((1, 9), 1e30))
    assert torch.isfinite(huge).all()


def test_clamp_near_identity_inside():
    clamp = M.SmoothRadialClamp()
    z = torch.zeros(1, 9, dtype=D64)
    z[0, 1] = 0.3                                          # r = 0.3
    rel = ((clamp.to(D64)(z) - z).norm() / z.norm()).item()
    assert rel <= 1e-4


def test_clamp_monotone_and_gradcheck():
    clamp = M.SmoothRadialClamp().to(D64)
    r = torch.linspace(0.01, 5.0, 400, dtype=D64)
    z = torch.zeros(400, 9, dtype=D64)
    z[:, 1] = r
    r_out = clamp.radius(clamp(z))
    assert (r_out[1:] > r_out[:-1]).all()
    torch.manual_seed(1)
    zz = torch.randn(3, 9, dtype=D64, requires_grad=True)
    assert torch.autograd.gradcheck(clamp, (zz,))


def test_decoder_matches_chebval():
    dec = M.AnalyticDecoder()
    z = torch.randn(5, 9, dtype=torch.float32)
    ref = C.chebval(G.UNIFORM64, z.double().numpy().T)
    assert np.abs(dec(z).double().numpy() - ref).max() <= 1e-6


def test_lsq_encoder_recovers_polynomials():
    lsq = M.LsqEncoder()
    c = np.random.default_rng(2).standard_normal((10, 9)) * 0.1
    x = C.chebval(G.UNIFORM64, c.T)
    got = lsq(torch.tensor(x, dtype=D64)).numpy()
    assert np.abs(got - c).max() <= 1e-12


def test_model_compose_is_never_clamped():
    torch.manual_seed(3)
    model = M.Sanity3a()
    z1 = torch.zeros(1, 9)
    z1[0, 8] = 0.98                                        # 0.98·T_8
    z2 = torch.zeros(1, 9)
    z2[0, 1] = 0.98                                        # 0.98·x
    out = model.compose(z1, z2)
    assert torch.equal(out, E.compose(z1, z2))
    enc = model.encode(torch.randn(4, 64))
    assert enc.shape == (4, 9)
    assert (model.clamp.radius(enc) <= M.R_MAX + 1e-6).all()
