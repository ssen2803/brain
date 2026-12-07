"""בדיקת עשן ללולאת האימון של ספרינט 3a."""
import numpy as np
import torch

from stage_a import train_sanity as T


def test_train_loop_smoke():
    cfg = T.Config(steps=60, batch=32, warmup_min=20, warmup_window=10, warmup_max=30, ramp=10,
                   eval_every=10, log_every=10)
    train, val = T.make_pairs(256, seed=7), T.make_pairs(64, seed=8)
    norms = T.make_norms(train, cfg.var_floor_frac)
    model, hist = T.train_one(cfg, seed=0, train=train, val=val, norms=norms, verbose=False)
    assert hist["switch_step"] is not None and hist["switch_step"] <= 30
    assert np.isfinite(hist["step_log"]["grad_norm"]).all()
    assert all(np.isfinite(v["select"]) for v in hist["val"])
    s = hist["summary"]
    assert len(s["intervals"]) == 6
    assert set(s["spikes"]) == set(s["spikes_transition"]) | set(s["spikes_other"])
    with torch.no_grad():
        z = model.encode(train.x1[:8])
    assert (model.clamp.radius(z) <= 0.98 + 1e-6).all()
