"""בדיקות לספרינט 3b-v2: התניה ספקטרלית, רצפה גלובלית, warmup קבוע, אימון בלי LSQ וכלל הבחירה."""
import numpy as np
import pytest
import torch

from stage_a import models as M
from stage_a import train_sanity as T
from stage_a import train_sanity_3b_v2 as V2


def test_spectral_weights_values_and_encode_order():
    w = M.spectral_weights()
    expected = [1.0, 0.8, 0.5, 1 / 3.25, 0.2, 1 / 7.25, 0.1, 1 / 13.25, 1 / 17]
    assert torch.allclose(w, torch.tensor(expected, dtype=torch.float32), atol=1e-7)
    torch.manual_seed(0)
    m = M.Sanity3bV2()
    x = torch.randn(6, 64)
    assert torch.allclose(m.encode(x), m.clamp(m.encoder(x) * w))
    assert (m.clamp.radius(m.encode(x * 100)) <= M.R_MAX + 1e-6).all()


def test_trace_floor_penalty():
    cfg = V2.Config3bV2()
    norms = T.Norms(var_x=1.0, var_x12=1.0, gamma=None)
    big = torch.randn(512, 9)                                   # tr Cov ≈ 9
    assert float(T.variance_penalty(big, norms, cfg)) == 0.0
    small = 0.01 * torch.randn(512, 9)
    assert float(T.variance_penalty(small, norms, cfg)) > 0.9


def test_v2_training_never_uses_lsq_and_switches_at_fixed_step(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("LsqEncoder used during 3b-v2 training")

    monkeypatch.setattr(M.LsqEncoder, "forward", boom)
    cfg = V2.Config3bV2(steps=60, batch=32, warmup_fixed=20, ramp=10, eval_every=10, log_every=10)
    train, val = T.make_pairs(256, seed=7), T.make_pairs(64, seed=8)
    norms = T.make_norms(train, cfg.var_floor_frac, floor=cfg.var_floor)
    assert norms.gamma is None
    model, hist = T.train_one(cfg, seed=0, train=train, val=val, norms=norms, verbose=False)
    assert isinstance(model, M.Sanity3bV2)
    assert hist["switch_step"] == 20
    assert hist["step_log"]["w"][19] == 0 and hist["step_log"]["w"][20] > 0
    assert np.isfinite(V2.val_energy(model, val))
    with pytest.raises(AssertionError):
        T.make_norms(train, cfg.var_floor_frac, floor="per_degree")


def test_select_lambda_rule():
    rows = [{"lam_reg": 1e-5, "energy_val": 0.30, "val": {"select": 0.05}},
            {"lam_reg": 1e-4, "energy_val": 0.25, "val": {"select": 0.03}},
            {"lam_reg": 1e-3, "energy_val": 0.05, "val": {"select": 0.01}}]   # הכי טוב אבל קרס
    assert V2.select_lambda(rows) == {"lam_reg": 1e-4, "any_eligible": True}
    none = [dict(r, energy_val=0.0) for r in rows]
    assert V2.select_lambda(none) == {"lam_reg": 1e-3, "any_eligible": False}
