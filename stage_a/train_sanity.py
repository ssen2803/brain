"""אימון בדיקת השפיות של ספרינט 3a (מפענח אנליטי, 2 זרעים).

הרצה:  python -m stage_a.train_sanity --out results/sanity_3a

שלשות: x12 = x2∘x1 (x1 מופעל ראשון), ולכן L_eq = ‖compose(z2, z1) − sg(E(x12))‖².
האימון והוולידציה רואים k≤2 בלבד. k=3,4 קיימים רק בסט המבחן.
"""
from __future__ import annotations

import argparse
import copy
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from stage_a import data_gen as G
from stage_a import models as M
from stage_a import set_precision_policy
from stage_a.oracle_eval import chain_truth


@dataclass
class Config:
    steps: int = 20_000
    batch: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    clip: float = 1.0
    width: int = 256
    lam_eq: float = 1.0
    lam_comp: float = 1.0
    lam_reg: float = 1e-5
    lam_var: float = 1.0
    var_floor_frac: float = 0.5
    warmup_window: int = 1000
    warmup_rel: float = 0.01
    warmup_min: int = 2000
    warmup_max: int = 8000
    ramp: int = 1000
    eval_every: int = 500
    log_every: int = 100
    spike_factor: float = 10.0
    n_train: int = 20_000
    n_val: int = 2_000
    n_test: int = 2_000
    seed_train_data: int = 100
    seed_val_data: int = 200
    seed_test_data: int = 300
    stop_grad_target: bool = True
    decoder: str = "analytic"            # "analytic" (3a) או "learned" (3b)
    dec_width: int = M.DEC_WIDTH
    lr_schedule: str = "cosine_all"      # "cosine_all" (3a) או "cosine_after_warmup" (3b)
    eta_min_frac: float = 0.1
    spectral_precond: bool = False       # 3b-v2: z_raw · w_k לפני ההטלה
    warmup_mode: str = "criterion"       # "criterion" (3a, 3b) או "fixed" (3b-v2)
    warmup_fixed: int = 500
    var_floor: str = "per_degree"        # "per_degree" (3a, 3b, מכויל על LSQ), "trace" (3b-v2) או "none"
    var_trace_min: float = 0.15
    model: str = ""                      # ספרינט 4: "cheb", "matrix", "latent_mlp", "additive" (ריק = 3a/3b)
    device: str = "cpu"


def build_model(cfg: Config) -> M.Sanity3a:
    if cfg.model:
        from stage_a import baselines
        return baselines.build(cfg.model, cfg.width, cfg.dec_width)
    if cfg.decoder == "analytic" and not cfg.spectral_precond:
        return M.Sanity3a(cfg.width)
    if cfg.decoder == "learned":
        cls = M.Sanity3bV2 if cfg.spectral_precond else M.Sanity3b
        return cls(cfg.width, cfg.dec_width)
    raise ValueError(f"unsupported decoder/precond combination: {cfg.decoder!r}, {cfg.spectral_precond}")


def lr_factor(step: int, switch: int | None, cfg: Config) -> float:
    """לוח הזמנים של 3b: קבוע עד מעבר ה־warmup, ואחריו cosine עד eta_min_frac בסוף האימון."""
    if switch is None:
        return 1.0
    frac = min(1.0, (step - switch) / max(cfg.steps - switch, 1))
    return cfg.eta_min_frac + (1.0 - cfg.eta_min_frac) * 0.5 * (1.0 + np.cos(np.pi * frac))


# ---------- דאטה ----------

@dataclass
class PairSet:
    x1: torch.Tensor
    x2: torch.Tensor
    x12: torch.Tensor

    def __len__(self) -> int:
        return self.x1.shape[0]

    def take(self, idx) -> "PairSet":
        return PairSet(self.x1[idx], self.x2[idx], self.x12[idx])

    def to(self, device) -> "PairSet":
        return PairSet(self.x1.to(device), self.x2.to(device), self.x12.to(device))


def make_pairs(n: int, seed: int) -> PairSet:
    bank, idx, _ = G.make_chains(n, k_max=2, eps1=1e-3, seed=seed)
    x12 = bank.evaluate(idx[:, 1], bank.evaluate(idx[:, 0], G.UNIFORM64))
    arrs = (bank.samples64[idx[:, 0]], bank.samples64[idx[:, 1]], x12)
    return PairSet(*(torch.tensor(a, dtype=torch.float32) for a in arrs))


@dataclass
class TestSet:
    xs: list            # x_t לכל מיקום t: [n, 64] float32
    xk: list            # דגימות של השרשרת x_{1:k}: [n, 64] float32
    truth: list         # P_8 F_k: [n, 9] float64
    c9: list            # P_8 a_t לכל מיקום: [n, 9] float64
    truth_rev12: np.ndarray   # P_8(a1∘a2), לנאמנות הקומוטטור


def make_test(n: int, seed: int) -> TestSet:
    bank, idx, _ = G.make_chains(n, k_max=4, eps1=1e-3, seed=seed)
    xs = [torch.tensor(bank.samples64[idx[:, t]], dtype=torch.float32) for t in range(4)]
    y, xk = G.UNIFORM64, []
    for t in range(4):
        y = bank.evaluate(idx[:, t], y)
        xk.append(torch.tensor(y, dtype=torch.float32))
    tr = chain_truth(bank, idx)
    rev = G.cheb_coeffs_from_fn(lambda t: bank.evaluate(idx[:, 0], bank.evaluate(idx[:, 1], t)),
                                n_keep=M.N + 1)
    return TestSet(xs, xk, [tr[k]["coef"][:, : M.N + 1] for k in range(1, 5)],
                   [bank.c9[idx[:, t]] for t in range(4)], rev)


@dataclass
class Norms:
    var_x: float
    var_x12: float
    gamma: torch.Tensor | None   # רצפת סטיית התקן ל־c_1..c_8 (רק במצב per_degree)


def make_norms(train: PairSet, frac: float, floor: str = "per_degree") -> Norms:
    """נרמול מהדאטה. LSQ מחושב רק עבור רצפת השונות לכל דרגה (3a, 3b)."""
    X = torch.cat([train.x1, train.x2, train.x12])
    gamma = None
    if floor == "per_degree":
        gamma = (frac * M.LsqEncoder()(X.double())[:, 1:].std(0)).float()
    return Norms(var_x=float(X.var(0).mean()), var_x12=float(train.x12.var(0).mean()), gamma=gamma)


def variance_penalty(Z: torch.Tensor, norms: Norms, cfg: Config) -> torch.Tensor:
    if cfg.var_floor == "per_degree":
        return (F.relu(1.0 - Z[:, 1:].std(0) / norms.gamma.to(Z.device)) ** 2).mean()
    if cfg.var_floor == "trace":
        return F.relu(1.0 - Z.var(0).sum() / cfg.var_trace_min) ** 2
    if cfg.var_floor == "none":
        return Z.new_zeros(())
    raise ValueError(f"unknown var_floor {cfg.var_floor!r}")


# ---------- הפסדים ----------

K2 = torch.arange(M.N + 1, dtype=torch.float32) ** 2


def compute_losses(model: M.Sanity3a, b: PairSet, norms: Norms, w: float, cfg: Config):
    B = len(b)
    X = torch.cat([b.x1, b.x2, b.x12])
    Z = model.encode(X)
    z1, z2, z12 = Z[:B], Z[B:2 * B], Z[2 * B:]
    rec_i = ((model.decode(Z) - X) ** 2).mean(1) / norms.var_x
    pred = model.compose(z2, z1)                                  # x12 = x2∘x1
    tgt = z12.detach() if cfg.stop_grad_target else z12
    denom = z12.detach().var(0).sum().clamp_min(1e-12)            # sg(tr Cov)
    eq_i = ((pred - tgt) ** 2).sum(1) / denom
    comp_i = ((model.decode(pred) - b.x12) ** 2).mean(1) / norms.var_x12
    reg = model.reg(Z) if hasattr(model, "reg") else (Z.abs() * K2.to(Z.device)).sum(1).mean()
    var_pen = variance_penalty(Z, norms, cfg)
    total = (rec_i.mean() + w * (cfg.lam_eq * eq_i.mean() + cfg.lam_comp * comp_i.mean())
             + cfg.lam_reg * reg + cfg.lam_var * var_pen)
    per_pair = rec_i.view(3, B).mean(0) + w * (cfg.lam_eq * eq_i + cfg.lam_comp * comp_i)
    parts = {k: v.detach() for k, v in (("rec", rec_i.mean()), ("eq", eq_i.mean()),
                                         ("comp", comp_i.mean()), ("reg", reg), ("var", var_pen))}
    parts["p99"] = torch.quantile(per_pair.detach(), 0.99)
    return total, parts


@torch.no_grad()
def validate(model: M.Sanity3a, val: PairSet, norms: Norms, cfg: Config) -> dict:
    model.eval()
    _, parts = compute_losses(model, val, norms, 1.0, cfg)
    model.train()
    v = {k: float(parts[k]) for k in ("rec", "eq", "comp")}
    v["select"] = v["rec"] + v["eq"] + v["comp"]
    return v


# ---------- אימון ----------

def train_one(cfg: Config, seed: int, train: PairSet, val: PairSet, norms: Norms,
              verbose: bool = True) -> tuple[M.Sanity3a, dict]:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)                     # על CPU: אותו רצף אינדקסים בכל התקן
    device = torch.device(cfg.device)
    model = build_model(cfg).to(device)
    train, val = train.to(device), val.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.lr_schedule == "cosine_all":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.steps,
                                                           eta_min=cfg.eta_min_frac * cfg.lr)
    elif cfg.lr_schedule == "cosine_after_warmup":
        sched = None
    else:
        raise ValueError(f"unknown lr_schedule {cfg.lr_schedule!r}")
    S = cfg.steps
    rec_hist = np.zeros(S)
    step_log = {k: np.zeros(S) for k in ("grad_norm", "clipped", "rec", "eq", "comp", "p99", "w", "lr")}
    val_log, switch, best = [], None, (np.inf, None, None)
    t0 = time.time()
    for step in range(S):
        idx = torch.randint(len(train), (cfg.batch,), generator=gen).to(device)
        w = 0.0 if switch is None else min(1.0, (step - switch + 1) / cfg.ramp)
        total, parts = compute_losses(model, train.take(idx), norms, w, cfg)
        opt.zero_grad(set_to_none=True)
        total.backward()
        gn_t = torch.nn.utils.clip_grad_norm_(params, cfg.clip)
        if sched is None:
            for group in opt.param_groups:
                group["lr"] = cfg.lr * lr_factor(step, switch, cfg)
        step_log["lr"][step] = opt.param_groups[0]["lr"]
        opt.step()
        if sched is not None:
            sched.step()
        gn, rec, eq, comp, p99 = torch.stack([gn_t, parts["rec"], parts["eq"], parts["comp"],
                                              parts["p99"]]).tolist()            # סנכרון אחד לצעד
        rec_hist[step] = rec
        step_log["rec"][step], step_log["eq"][step], step_log["comp"][step], step_log["p99"][step] = rec, eq, comp, p99
        step_log["grad_norm"][step], step_log["clipped"][step], step_log["w"][step] = gn, gn > cfg.clip, w
        done = step + 1
        m = min(100, cfg.warmup_window)                           # חלון הממוצע
        if cfg.warmup_mode == "fixed":
            if switch is None and done >= cfg.warmup_fixed:
                switch = done
        elif switch is None and done >= max(cfg.warmup_min, cfg.warmup_window + m):
            recent = rec_hist[done - m:done].mean()
            past = rec_hist[done - cfg.warmup_window - m:done - cfg.warmup_window].mean()
            if (past - recent) / past < cfg.warmup_rel or done >= cfg.warmup_max:
                switch = done
        if done % cfg.eval_every == 0:
            v = validate(model, val, norms, cfg)
            v["step"] = done
            val_log.append(v)
            eligible = switch is not None and done >= switch + cfg.ramp
            if eligible and v["select"] < best[0]:
                best = (v["select"], done, copy.deepcopy(model.state_dict()))
            if verbose and done % (cfg.eval_every * 8) == 0:
                print(f"  seed {seed} step {done}: rec {v['rec']:.2e} eq {v['eq']:.2e} "
                      f"comp {v['comp']:.2e} | warmup switch {switch} | {time.time() - t0:.0f}s")
    if best[2] is not None:
        model.load_state_dict(best[2])
    hist = {"step_log": step_log, "val": val_log, "switch_step": switch, "best_step": best[1],
            "seconds": time.time() - t0}
    hist["summary"] = stability_summary(step_log, switch, cfg)
    return model, hist


def stability_summary(log: dict, switch: int | None, cfg: Config) -> dict:
    gn, clipped = log["grad_norm"], log["clipped"].astype(bool)
    S = len(gn)
    spikes = []
    for i in range(200, S):
        med = np.median(gn[i - 200:i])
        if gn[i] > cfg.spike_factor * med:
            spikes.append(i + 1)
    after = slice(switch or S, S)
    t_end = (switch + cfg.ramp + 200) if switch else -1          # חלון המעבר: הפעלת L_eq ו־L_comp
    spikes_transition = [s for s in spikes if switch and switch <= s <= t_end]
    spikes_other = [s for s in spikes if s not in spikes_transition]
    L = cfg.log_every
    intervals = []
    for i0 in range(0, S, L):
        sl = slice(i0, i0 + L)
        intervals.append({"step": i0 + L, "rec": float(log["rec"][sl].mean()),
                          "eq": float(log["eq"][sl].mean()), "comp": float(log["comp"][sl].mean()),
                          "max_grad_norm": float(gn[sl].max()), "clip_rate": float(clipped[sl].mean()),
                          "p99_mean": float(log["p99"][sl].mean()), "p99_max": float(log["p99"][sl].max())})
    return {"clip_rate_all": float(clipped.mean()),
            "clip_rate_after_warmup": float(clipped[after].mean()) if switch else None,
            "max_grad_norm": float(gn.max()), "max_grad_norm_step": int(gn.argmax()) + 1,
            "median_grad_norm": float(np.median(gn)),
            "spikes": spikes, "n_spikes": len(spikes),
            "spikes_transition": spikes_transition, "spikes_other": spikes_other,
            "transition_window": [switch, t_end] if switch else None,
            "p99_max": float(log["p99"].max()), "p99_last_interval": intervals[-1]["p99_mean"],
            "intervals": intervals}


# ---------- ראשי ----------

def main(argv=None) -> None:
    from stage_a import sanity_eval

    p = argparse.ArgumentParser(description="Stage A sprint 3a: analytic-decoder sanity run")
    p.add_argument("--out", type=Path, default=Path("results/sanity_3a"))
    p.add_argument("--steps", type=int, default=Config.steps)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--n-train", type=int, default=Config.n_train)
    a = p.parse_args(argv)
    set_precision_policy()
    cfg = Config(steps=a.steps, n_train=a.n_train)
    if cfg.steps < cfg.warmup_max + cfg.ramp + cfg.eval_every:   # הרצת עשן קצרה
        cfg.warmup_min, cfg.warmup_window = min(cfg.warmup_min, cfg.steps // 4), min(cfg.warmup_window, cfg.steps // 8)
        cfg.warmup_max, cfg.ramp, cfg.eval_every = cfg.steps // 2, max(cfg.steps // 10, 1), max(cfg.steps // 10, 1)
    t0 = time.time()
    train, val = make_pairs(cfg.n_train, cfg.seed_train_data), make_pairs(cfg.n_val, cfg.seed_val_data)
    test = make_test(cfg.n_test, cfg.seed_test_data)
    norms = make_norms(train, cfg.var_floor_frac)
    print(f"data ready in {time.time() - t0:.0f}s")
    runs = {}
    for seed in a.seeds:
        model, hist = train_one(cfg, seed, train, val, norms)
        runs[seed] = (model, hist)
    sanity_eval.write_all(a.out, cfg, runs, test, norms, seconds=time.time() - t0)


if __name__ == "__main__":
    main()
