"""בדיקות היחידה של ספרינט 1: מנוע ההרכבה, Carleman והייחוסים המדויקים."""
import numpy as np
import pytest
import torch
from numpy.polynomial import chebyshev as C

from stage_a import cheb_engine as E
from stage_a import cheb_reference as R

N = 8
D64 = torch.float64
DENSE = np.cos(np.linspace(0.0, np.pi, 4097))  # רשת Chebyshev–Lobatto צפופה
TOL64 = 1e-13


def T(k, dtype=D64):
    c = torch.zeros(N + 1, dtype=dtype)
    c[k] = 1.0
    return c


def sample_class(kind, decay, m, rng):
    """מחלקות הקלט מהחוזה: כדור L1 ברדיוס 0.95 או כדור sup ברדיוס 0.99."""
    c = rng.standard_normal((m, N + 1)) * decay ** np.arange(N + 1)
    if kind == "l1":
        return c * 0.95 / np.abs(c).sum(1, keepdims=True)
    sup = np.abs(C.chebval(DENSE, c.T)).max(1)
    return c * 0.99 / sup[:, None]


def maxabs(a, b):
    return (torch.as_tensor(a) - torch.as_tensor(b)).abs().max().item()


def test_tm_tn():
    assert maxabs(E.compose(T(2), T(4)), T(8)) <= TOL64
    assert E.compose(T(3), T(3)).abs().max().item() <= TOL64


def test_t8_t8_aliasing():
    assert E.n_points(8, 64) == 37
    assert E.compose(T(8), T(8)).abs().max().item() <= TOL64
    # ביקורת שלילית: עם 36 נקודות T_64 מתקפל ל־−T_8
    assert E.compose(T(8), T(8), n=36).abs().max().item() > 0.5


def test_unit_and_constants():
    rng = np.random.default_rng(1)
    f, g = (torch.tensor(v) for v in sample_class("sup", 0.6, 2, rng))
    assert maxabs(E.compose(f, T(1)), f) <= TOL64
    assert maxabs(E.compose(T(1), f), f) <= TOL64
    c = 0.37 * T(0)
    assert maxabs(E.compose(c, g), c) <= TOL64
    f_at_c = E.evaluate(f, torch.tensor([0.37], dtype=D64))[0]
    assert maxabs(E.compose(f, c), f_at_c * T(0)) <= TOL64


def test_linear_in_f():
    rng = np.random.default_rng(2)
    f1, f2, g = (torch.tensor(v) for v in sample_class("sup", 0.6, 3, rng))
    lhs = E.compose(0.3 * f1 - 1.7 * f2, g)
    rhs = 0.3 * E.compose(f1, g) - 1.7 * E.compose(f2, g)
    assert maxabs(lhs, rhs) <= TOL64


def test_z2():
    rng = np.random.default_rng(3)
    f, g = (torch.tensor(v) for v in sample_class("sup", 1.0, 2, rng))
    lhs = E.compose(E.conj_z2(f), E.conj_z2(g))
    assert maxabs(lhs, E.conj_z2(E.compose(f, g))) <= TOL64


@pytest.mark.parametrize("kind", ["l1", "sup"])
@pytest.mark.parametrize("decay", [0.6, 1.0])
def test_engine_vs_reference(kind, decay):
    rng = np.random.default_rng(10 + int(10 * decay) + (kind == "sup"))
    f, g = sample_class(kind, decay, 2000, rng), sample_class(kind, decay, 2000, rng)
    h64 = E.compose(torch.tensor(f), torch.tensor(g)).numpy()
    ref = np.stack([R.ref_compose_full(f[i], g[i]) for i in range(50)])
    e64 = np.abs(h64[:50] - ref).max()
    f32, g32 = (torch.tensor(v, dtype=torch.float32) for v in (f, g))
    err32 = np.abs(E.compose(f32, g32).double().numpy() - h64).max(1)
    print(f"\n[{kind}, decay {decay}] fp64 vs numpy-65: {e64:.1e} | fp32 median "
          f"{np.median(err32):.1e}, max {err32.max():.1e}")
    assert e64 <= TOL64
    assert np.median(err32) <= 1e-7
    assert err32.max() <= 1e-6


def test_carleman():
    rng = np.random.default_rng(5)
    f, g, h = (torch.tensor(v) for v in sample_class("sup", 0.6, 3, rng))
    assert maxabs(E.carleman(g) @ f, E.compose(f, g)) <= TOL64
    aff = torch.zeros(N + 1, dtype=D64)
    aff[0], aff[1] = 0.2, 0.7
    K_affh = E.carleman(E.compose(aff, h))                       # K(aff∘h)
    assert maxabs(K_affh, E.carleman(h) @ E.carleman(aff)) <= TOL64
    rev = maxabs(K_affh, E.carleman(aff) @ E.carleman(h))        # סדר הפוך
    gen = maxabs(E.carleman(E.compose(g, h)), E.carleman(h) @ E.carleman(g))
    print(f"\nreversed order gap {rev:.2e} | generic outer map gap {gen:.2e}")
    assert rev > 1e-3 and gen > 1e-3


def test_chain_reference_point_counts():
    rng = np.random.default_rng(7)
    for k, n in ((3, 261), (4, 2053)):
        assert E.n_points(8, 8 ** k) == n
        maps = sample_class("sup", 0.6, k, rng)                   # סדר זמן a1..ak
        proj = R.ref_chain_projection(maps)
        full = R.ref_chain_full(list(maps))
        assert np.abs(proj - full).max() <= 1e-12
    # rollout מדויק כששתי המפות הפנימיות אפיניות
    maps = sample_class("sup", 0.6, 4, rng)
    maps[0] = 0.0
    maps[0, 0], maps[0, 1] = 0.1, -0.8
    maps[1] = 0.0
    maps[1, 0], maps[1, 1] = -0.05, 0.9
    exact = R.ref_chain_projection(maps)
    assert np.abs(E.rollout(torch.tensor(maps)).numpy() - exact).max() <= TOL64


def test_range():
    rng = np.random.default_rng(9)
    f, g = sample_class("sup", 1.0, 500, rng), sample_class("sup", 1.0, 500, rng)
    true = C.chebval(C.chebval(DENSE[None, :], g.T[:, :, None], tensor=False),
                     f.T[:, :, None], tensor=False)
    assert np.abs(true).max() <= 1.0
    h = E.compose(torch.tensor(f), torch.tensor(g)).numpy()
    over = np.maximum(np.abs(C.chebval(DENSE, h.T)).max(1) - 1.0, 0.0)
    print(f"\nP_N overshoot above 1: share {np.mean(over > 0):.1%}, "
          f"p99 {np.quantile(over, 0.99):.2e}, max {over.max():.2e}")
    assert over.max() < 0.5


def test_gradcheck():
    rng = np.random.default_rng(11)
    f = torch.tensor(sample_class("sup", 0.6, 2, rng), requires_grad=True)
    g = torch.tensor(sample_class("sup", 0.6, 2, rng), requires_grad=True)
    assert torch.autograd.gradcheck(E.compose, (f, g))
    g_edge = (0.999 * T(1)).unsqueeze(0).requires_grad_(True)    # |G| ≈ 0.999
    assert torch.autograd.gradcheck(E.compose, (f, g_edge))
    x = torch.tensor([[-0.999, 0.0, 0.999]], dtype=D64, requires_grad=True)
    assert torch.autograd.gradcheck(E.evaluate, (f, x))


def test_outside_domain_no_nan():
    rng = np.random.default_rng(12)
    f = torch.tensor(sample_class("sup", 0.6, 1, rng)[0], requires_grad=True)
    g = (1.3 * T(2)).requires_grad_(True)                         # |G| מגיע ל־1.3
    h = E.compose(f, g)
    ref = R.ref_compose_full(f.detach().numpy(), g.detach().numpy())
    assert np.abs(h.detach().numpy() - ref).max() <= 1e-12 * max(1.0, np.abs(ref).max())
    h.sum().backward()
    assert torch.isfinite(f.grad).all() and torch.isfinite(g.grad).all()


def test_shapes():
    rng = np.random.default_rng(13)
    base = torch.tensor(sample_class("sup", 0.6, 24, rng))
    assert E.compose(base[0], base[1]).shape == (9,)
    assert E.compose(base[:4], base[4:8]).shape == (4, 9)
    f3, g3 = base[:12].reshape(4, 3, 9), base[12:].reshape(4, 3, 9)
    assert E.compose(f3, g3).shape == (4, 3, 9)
    assert E.carleman(g3).shape == (4, 3, 9, 9)
    chain = base[:12].reshape(4, 3, 9)                            # [B, k, 9]
    assert E.rollout(chain).shape == (4, 9)


def test_dtype_mismatch_raises():
    with pytest.raises(ValueError):
        E.compose(T(2, torch.float32), T(3))
    with pytest.raises(ValueError):
        E.compose(T(2), torch.zeros(5, dtype=D64))


def test_bracketings_count():
    rng = np.random.default_rng(14)
    maps = [torch.tensor(v) for v in sample_class("sup", 0.6, 4, rng)]
    for k, count in ((3, 2), (4, 5)):
        br = E.all_bracketings(maps[:k])
        assert len(br) == count
        assert len({name for name, _ in br}) == count
        roll = E.rollout(maps[:k])
        assert min(maxabs(v, roll) for _, v in br) == 0.0         # rollout הוא אחד מהם
