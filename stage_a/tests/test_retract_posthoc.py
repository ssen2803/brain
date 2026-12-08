"""בדיקות לאבחון ה־retract הפוסט־הוק: הסיכום, כללי הקריאה, האנרגיה, פיזור הסוגריים וסימן ה־Z₂."""
from types import SimpleNamespace

import numpy as np
import torch
from numpy.polynomial import chebyshev as C

from stage_a import data_gen as G
from stage_a import diag_latent as DL
from stage_a import retract_posthoc as RP
from stage_a import sanity_eval_3b as SE3


def test_summarize_median_and_range():
    s = RP.summarize([3.0, 1.0, 2.0, 10.0])
    assert s == {"median": 2.5, "min": 1.0, "max": 10.0}


def test_verdict_rules():
    assert RP.verdict(0.99, 0.01, 0.78) == "closed"
    assert RP.verdict(0.99, 0.20, 0.78) == "narrowed"         # |a| גבוה, אבל רחוק מ־P_8
    assert RP.verdict(0.90, 0.01, 0.78) == "narrowed"
    assert RP.verdict(0.70, 0.01, 0.78) == "persists"


def test_energy_deg2plus_definition():
    Z = np.array([[5.0, 1.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    assert abs(RP.energy_deg2plus(Z) - 0.25) < 1e-15            # (1/2 + 0) / 2, ‏c_0 לא נספר


def test_bracket_spread_is_zero_for_an_associative_composer():
    rng = np.random.default_rng(0)
    zs = [torch.as_tensor(rng.normal(size=(50, 9))) for _ in range(4)]
    add = SimpleNamespace(compose=lambda a, b: a + b)
    tgt = sum(z.numpy() for z in zs)
    assert RP.bracket_spread(add, zs, tgt)["max"] < 1e-28


def test_full_interval_readout_sign_convention():
    rng = np.random.default_rng(1)
    c = rng.normal(size=(40, 9)) * 0.3 / np.arange(1, 10)
    X = C.chebval(G.UNIFORM64, c.T)
    varx = float(X.var(0).mean())
    assert DL.fixed_readout(c, X, varx, 1.0, 0.0, 1.0, 0.0)["max"] < 1e-24
    # conj_z2: c_k → (−1)^{k+1} c_k, כלומר f̃(−t) = −f(t): הקריאה עם a = α = −1
    assert DL.fixed_readout(SE3.conj_np(c), X, varx, -1.0, 0.0, -1.0, 0.0)["max"] < 1e-24
