"""ספרינט 3b-v2: ריצת תיקון ממוקדת למפענח הנלמד.

הרצה:  python -m stage_a.train_sanity_3b_v2 --out results/sanity_3b_v2

שינויים מול 3b (המפרט: docs/specs/2026-12-07-stage-a-sprint3b-v2.md):
1. התניה ספקטרלית קבועה w_k = 1/(1+(k/2)²) על הפלט הגולמי של המקודד, לפני ההטלה.
2. warmup קבוע של 500 צעדים (L_rec + L_reg + רצפה), ואחריו ramp של 1,500 צעדים ל־L_eq ול־L_comp.
3. רצפת שונות גלובלית tr Cov(z) ≥ 0.15, בלי LSQ ובלי שום נתון אמת באימון.
4. בחירת λ_reg מתוך {1e-5, 1e-4, 1e-3} על זרע 0 בלבד, לפי ולידציה של k=2 ואי־קריסה אפינית.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from stage_a import set_precision_policy
from stage_a import train_sanity as T
from stage_a import train_sanity_3b as T3

LAM_GRID = (1e-5, 1e-4, 1e-3)
ENERGY_MIN = 0.10


@dataclass
class Config3bV2(T3.Config3b):
    ramp: int = 1_500
    spectral_precond: bool = True
    warmup_mode: str = "fixed"
    warmup_fixed: int = 500
    var_floor: str = "trace"
    var_trace_min: float = 0.15


@torch.no_grad()
def val_energy(model, val: T.PairSet) -> float:
    """אנרגיה בדרגות ≥ 2 של קודי המפות הבודדות בולידציה (x1, x2). בלי נתוני אמת."""
    Z = model.encode(torch.cat([val.x1, val.x2])).double()
    return float(((Z[:, 2:] ** 2).sum(1) / (Z[:, 1:] ** 2).sum(1).clamp_min(1e-30)).mean())


def val_at_best(hist: dict) -> dict:
    target = hist["best_step"] or hist["val"][-1]["step"]
    return next(r for r in hist["val"] if r["step"] == target)


def select_lambda(sweep: list[dict]) -> dict:
    """הכלל הרשום מראש: מבין הכשירים (אנרגיה ≥ 0.10), ה־select הנמוך ביותר על הולידציה."""
    eligible = [r for r in sweep if r["energy_val"] >= ENERGY_MIN]
    pool = eligible or sweep
    best = min(pool, key=lambda r: r["val"]["select"])
    return {"lam_reg": best["lam_reg"], "any_eligible": bool(eligible)}


def save_checkpoint(path: Path, model, cfg, seed: int, hist: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": asdict(cfg), "seed": seed,
                "best_step": hist["best_step"], "switch_step": hist["switch_step"]}, path)


def _shorten_for_smoke(cfg: Config3bV2) -> None:
    if cfg.steps < 10_000:
        cfg.warmup_fixed = min(cfg.warmup_fixed, cfg.steps // 4)
        cfg.ramp = max(cfg.steps // 10, 1)
        cfg.eval_every = max(cfg.steps // 10, 1)
    if cfg.probe_steps < 4 * cfg.probe_eval_every:
        cfg.probe_eval_every = max(cfg.probe_steps // 4, 1)


def main(argv=None) -> None:
    from stage_a import sanity_eval_3b_v2

    p = argparse.ArgumentParser(description="Stage A sprint 3b-v2: targeted fix run")
    p.add_argument("--out", type=Path, default=Path("results/sanity_3b_v2"))
    p.add_argument("--steps", type=int, default=Config3bV2.steps)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--n-train", type=int, default=Config3bV2.n_train)
    p.add_argument("--probe-steps", type=int, default=Config3bV2.probe_steps)
    p.add_argument("--grid", type=float, nargs="+", default=list(LAM_GRID))
    a = p.parse_args(argv)
    set_precision_policy()
    cfg = Config3bV2(steps=a.steps, n_train=a.n_train, probe_steps=a.probe_steps)
    _shorten_for_smoke(cfg)
    t0 = time.time()
    train, val = T.make_pairs(cfg.n_train, cfg.seed_train_data), T.make_pairs(cfg.n_val, cfg.seed_val_data)
    test = T.make_test(cfg.n_test, cfg.seed_test_data)
    norms = T.make_norms(train, cfg.var_floor_frac, floor=cfg.var_floor)
    assert norms.gamma is None
    print(f"data ready in {time.time() - t0:.0f}s", flush=True)
    sel_seed, ck = a.seeds[0], a.out / "checkpoints"
    sweep, sweep_models = [], {}
    for lam in a.grid:
        c = replace(cfg, lam_reg=lam)
        print(f"  sweep: lam_reg {lam:g}, seed {sel_seed}", flush=True)
        model, hist = T.train_one(c, sel_seed, train, val, norms)
        row = {"lam_reg": lam, "val": val_at_best(hist), "energy_val": val_energy(model, val),
               "best_step": hist["best_step"], "switch_step": hist["switch_step"]}
        row["eligible"] = row["energy_val"] >= ENERGY_MIN
        sweep.append(row)
        sweep_models[lam] = (model, hist)
        save_checkpoint(ck / f"seed{sel_seed}_lam{lam:g}.pt", model, c, sel_seed, hist)
        print(f"    val select {row['val']['select']:.3e}, energy {row['energy_val']:.3f}", flush=True)
    choice = select_lambda(sweep)
    cfg = replace(cfg, lam_reg=choice["lam_reg"])
    print(f"  chosen lam_reg = {cfg.lam_reg:g}", flush=True)
    runs, probes = {sel_seed: sweep_models[cfg.lam_reg]}, {}
    for seed in a.seeds[1:]:
        model, hist = T.train_one(cfg, seed, train, val, norms)
        runs[seed] = (model, hist)
        save_checkpoint(ck / f"seed{seed}.pt", model, cfg, seed, hist)
    m0, h0 = runs[sel_seed]
    save_checkpoint(ck / f"seed{sel_seed}.pt", m0, cfg, sel_seed, h0)
    for seed, (model, _) in runs.items():
        probes[seed] = T3.train_probe(model, train, val, norms, cfg, seed)
    sanity_eval_3b_v2.write_all(a.out, cfg, runs, probes, {"rows": sweep, **choice}, test, norms,
                                seconds=time.time() - t0)


if __name__ == "__main__":
    main()
