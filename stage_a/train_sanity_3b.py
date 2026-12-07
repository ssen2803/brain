"""אימון בדיקת השפיות של ספרינט 3b: מפענח נלמד, 2 זרעים.

הרצה:  python -m stage_a.train_sanity_3b --out results/sanity_3b

לכל זרע:
1. המודל של 3b (מקודד + הטלה + C קפוא + מפענח נלמד), 30,000 צעדים.
2. Probe Decoder: ‏E ו־C קפואים, MLP גדול חדש מאומן על שחזור k=1,2 בלבד (בלי L_comp).
3. ביקורת מזווגת: אותה תצורה עם המפענח האנליטי של 3a (אפשר לבטל עם --no-control).

ההפסדים, הדאטה והפיצולים זהים ל־3a (`train_sanity`). k=3,4 קיימים רק בסט המבחן.
"""
from __future__ import annotations

import argparse
import copy
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from stage_a import models as M
from stage_a import set_precision_policy
from stage_a import train_sanity as T


@dataclass
class Config3b(T.Config):
    steps: int = 30_000
    ramp: int = 2_000
    decoder: str = "learned"
    dec_width: int = M.DEC_WIDTH
    lr_schedule: str = "cosine_after_warmup"
    probe_width: int = 512
    probe_depth: int = 3
    probe_steps: int = 10_000
    probe_batch: int = 512
    probe_lr: float = 1e-3
    probe_eval_every: int = 500


def train_probe(model: M.Sanity3a, train: T.PairSet, val: T.PairSet, norms: T.Norms,
                cfg: Config3b, seed: int, verbose: bool = True) -> tuple[M.LearnedDecoder, dict]:
    """מפענח בדיקה על E קפוא. רואה רק את E(x) של מפות k=1 (x1, x2) ו־k=2 (x12), אף פעם לא פלט של C."""
    with torch.no_grad():
        X = torch.cat([train.x1, train.x2, train.x12])
        Z = model.encode(X)
        Xv = torch.cat([val.x1, val.x2, val.x12])
        Zv = model.encode(Xv)
    torch.manual_seed(10_000 + seed)
    gen = torch.Generator().manual_seed(10_000 + seed)
    probe = M.LearnedDecoder(width=cfg.probe_width, depth=cfg.probe_depth).to(Z.device)
    opt = torch.optim.AdamW(probe.parameters(), lr=cfg.probe_lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.probe_steps,
                                                       eta_min=cfg.eta_min_frac * cfg.probe_lr)
    best, val_log, t0 = (np.inf, None, None), [], time.time()
    for step in range(cfg.probe_steps):
        idx = torch.randint(len(X), (cfg.probe_batch,), generator=gen).to(Z.device)
        loss = ((probe(Z[idx]) - X[idx]) ** 2).mean() / norms.var_x
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(), cfg.clip)
        opt.step()
        sched.step()
        done = step + 1
        if done % cfg.probe_eval_every == 0 or done == cfg.probe_steps:
            with torch.no_grad():
                v = float(((probe(Zv) - Xv) ** 2).mean() / norms.var_x)
            val_log.append({"step": done, "val_rec": v, "train_rec": float(loss.detach())})
            if v < best[0]:
                best = (v, done, copy.deepcopy(probe.state_dict()))
    probe.load_state_dict(best[2])
    probe.eval()
    if verbose:
        print(f"  probe seed {seed}: best val rec {best[0]:.2e} at step {best[1]} | {time.time() - t0:.0f}s")
    n_params = sum(p.numel() for p in probe.parameters())
    return probe, {"best_step": best[1], "val_best": best[0], "val": val_log, "n_params": n_params,
                   "seconds": time.time() - t0}


def _shorten_for_smoke(cfg: Config3b) -> None:
    if cfg.steps < cfg.warmup_max + cfg.ramp + cfg.eval_every:
        cfg.warmup_min, cfg.warmup_window = min(cfg.warmup_min, cfg.steps // 4), min(cfg.warmup_window, cfg.steps // 8)
        cfg.warmup_max, cfg.ramp, cfg.eval_every = cfg.steps // 2, max(cfg.steps // 10, 1), max(cfg.steps // 10, 1)
    if cfg.probe_steps < 4 * cfg.probe_eval_every:
        cfg.probe_eval_every = max(cfg.probe_steps // 4, 1)


def main(argv=None) -> None:
    from stage_a import sanity_eval_3b

    p = argparse.ArgumentParser(description="Stage A sprint 3b: learned-decoder sanity run")
    p.add_argument("--out", type=Path, default=Path("results/sanity_3b"))
    p.add_argument("--steps", type=int, default=Config3b.steps)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--n-train", type=int, default=Config3b.n_train)
    p.add_argument("--probe-steps", type=int, default=Config3b.probe_steps)
    p.add_argument("--no-control", action="store_true", help="skip the matched analytic-decoder control")
    a = p.parse_args(argv)
    set_precision_policy()
    cfg = Config3b(steps=a.steps, n_train=a.n_train, probe_steps=a.probe_steps)
    _shorten_for_smoke(cfg)
    t0 = time.time()
    train, val = T.make_pairs(cfg.n_train, cfg.seed_train_data), T.make_pairs(cfg.n_val, cfg.seed_val_data)
    test = T.make_test(cfg.n_test, cfg.seed_test_data)
    norms = T.make_norms(train, cfg.var_floor_frac)
    print(f"data ready in {time.time() - t0:.0f}s")
    runs, probes, control = {}, {}, {}
    for seed in a.seeds:
        model, hist = T.train_one(cfg, seed, train, val, norms)
        runs[seed] = (model, hist)
        probes[seed] = train_probe(model, train, val, norms, cfg, seed)
    if not a.no_control:
        ccfg = replace(cfg, decoder="analytic")
        for seed in a.seeds:
            print(f"  control (analytic decoder), seed {seed}")
            control[seed] = T.train_one(ccfg, seed, train, val, norms)
    sanity_eval_3b.write_all(a.out, cfg, runs, probes, control, test, norms, seconds=time.time() - t0)


if __name__ == "__main__":
    main()
