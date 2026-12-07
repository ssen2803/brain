"""בדיקות לכלי האבחון של הלטנט: התאמת תת־קטע וזנב הקומפוזיציה."""
import numpy as np
import torch
from numpy.polynomial import chebyshev as C

from stage_a import cheb_engine as E
from stage_a import data_gen as G
from stage_a import diag_latent as D


def _polys(n, seed):
    rng = np.random.default_rng(seed)
    c = np.zeros((n, 9))
    c[:, :9] = rng.standard_normal((n, 9)) * 0.4 / np.arange(1, 10) ** 2
    return c


def test_vander_matches_numpy():
    y = torch.linspace(-1.3, 1.3, 50, dtype=torch.float64)
    assert np.allclose(D.vander_t(y).numpy(), C.chebvander(y.numpy(), 8), atol=1e-12)


def test_subinterval_fit_recovers_an_affine_retract():
    f = _polys(300, 1)
    a, c = 0.6, 0.1
    z = E.conj_affine(torch.tensor(f), a, c).numpy()          # z(y) = a·f((y−c)/a) + c
    X = C.chebval(G.UNIFORM64, f.T)
    varx = float(X.var(0).mean())
    free = D.subinterval_fit(z, X, varx, constrained=False)
    assert abs(free["a"] - a) < 1e-6 and abs(free["c"] - c) < 1e-6
    assert abs(free["alpha"] - a) < 1e-6 and abs(free["beta"] - c) < 1e-6
    assert free["resid"]["max"] < 1e-12
    cons = D.subinterval_fit(z, X, varx, constrained=True)
    assert abs(cons["a"] - a) < 1e-6 and cons["resid"]["max"] < 1e-12


def test_composition_tail_is_zero_when_composition_fits_in_degree_8():
    f, g = np.zeros((5, 9)), _polys(5, 2)
    f[:, :3] = _polys(5, 3)[:, :3]                             # deg f = 2
    g[:, 5:] = 0.0                                              # deg g = 4
    assert D.composition_tail(f, g).max() < 1e-24
    assert (D.composition_tail(_polys(5, 4), _polys(5, 5)) > 0).all()
