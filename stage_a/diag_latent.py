"""אבחון הלטנט הנלמד של ספרינט 3b: האם נוצר retract על תת־קטע?

הרצה:
    python -m stage_a.diag_latent --regen      # משחזר את ה־checkpoints של 3b ושומר אותם
    python -m stage_a.diag_latent              # אבחון על ה־checkpoints השמורים

ריצת 3b לא שמרה משקלים. האימון דטרמיניסטי (אותו commit, אותם זרעים), ולכן השחזור
נבדק מול יומן הולידציה ב־`results/sanity_3b/sanity_3b.json` לפני שמירה.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from numpy.polynomial import chebyshev as C

from stage_a import cheb_engine as E
from stage_a import data_gen as G
from stage_a import models as M
from stage_a import sanity_eval as SE
from stage_a import set_precision_policy
from stage_a import train_sanity as T
from stage_a import train_sanity_3b as T3
from stage_a.oracle_eval import _jsonable, quant, tr_cov

RES_3B = Path("results/sanity_3b")
CKPT_DIR = RES_3B / "checkpoints"


def regen_3b(seeds=(0, 1)) -> dict:
    """מאמן מחדש את מודלי 3b (בלי probe ובלי ביקורת), בודק מול היומן ושומר."""
    set_precision_policy()
    logged = json.loads((RES_3B / "sanity_3b.json").read_text(encoding="utf-8"))
    cfg = T3.Config3b()
    train, val = T.make_pairs(cfg.n_train, cfg.seed_train_data), T.make_pairs(cfg.n_val, cfg.seed_val_data)
    norms = T.make_norms(train, cfg.var_floor_frac)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    report = {}
    for seed in seeds:
        t0 = time.time()
        model, hist = T.train_one(cfg, seed, train, val, norms, verbose=False)
        ref = logged["training"][str(seed)]
        diffs = [max(abs(a[k] - b[k]) for k in ("rec", "eq", "comp"))
                 for a, b in zip(hist["val"], ref["val"])]
        same = (hist["switch_step"] == ref["switch_step"] and hist["best_step"] == ref["best_step"]
                and len(hist["val"]) == len(ref["val"]))
        report[str(seed)] = {"switch_match": same, "max_val_abs_diff": float(max(diffs)),
                             "best_step": hist["best_step"], "seconds": time.time() - t0}
        torch.save({"state_dict": model.state_dict(), "config": "Config3b", "seed": seed,
                    "best_step": hist["best_step"], "reproduction": report[str(seed)]},
                   CKPT_DIR / f"seed{seed}.pt")
        print(f"seed {seed}: steps/best match {same}, max |val diff| {max(diffs):.2e}, "
              f"{time.time() - t0:.0f}s", flush=True)
    (CKPT_DIR / "reproduction.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def load_3b(seed: int) -> M.Sanity3b:
    ck = torch.load(CKPT_DIR / f"seed{seed}.pt", weights_only=True)
    model = M.Sanity3b()
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


# ---------- התאמת retract על תת־קטע ----------

def vander_t(y: torch.Tensor, n_deg: int = M.N) -> torch.Tensor:
    """T_0..T_n ב־y, ברקורסיה (גזיר ב־y). פלט [..., n_deg+1]."""
    cols = [torch.ones_like(y), y]
    for _ in range(2, n_deg + 1):
        cols.append(2 * y * cols[-1] - cols[-2])
    return torch.stack(cols[: n_deg + 1], -1)


def _readout(Z: torch.Tensor, a, c) -> torch.Tensor:
    """f̃(a·t + c) על 64 הנקודות האחידות, לכל מפה."""
    t = torch.as_tensor(G.UNIFORM64, dtype=Z.dtype)
    return Z @ vander_t(a * t + c).T


def _ab_closed_form(Ft: torch.Tensor, X: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    xm, fm = X.mean(), Ft.mean()
    alpha = ((X - xm) * (Ft - fm)).sum() / ((X - xm) ** 2).sum()
    return alpha, fm - alpha * xm


def subinterval_fit(Z: np.ndarray, X: np.ndarray, varx: float, constrained: bool) -> dict:
    """min על (a, c, α, β) של mean (f̃(a·t + c) − (α·f(t) + β))² / Var(x), גלובלית על כל המפות.

    retract מדויק f̃ = φ∘f∘q עם φ(y) = a·y + c ו־q∘φ = id נותן f̃(a·t + c) = a·f(t) + c,
    כלומר α = a ו־β = c. ‏constrained=True כופה את זה; אחרת α ו־β חופשיים.
    """
    Zt, Xt = torch.as_tensor(Z, dtype=torch.float64), torch.as_tensor(X, dtype=torch.float64)
    sub = torch.as_tensor(np.random.default_rng(0).choice(len(Z), size=min(2000, len(Z)), replace=False))
    Zs, Xs = Zt[sub], Xt[sub]
    best = (np.inf, None)
    for a in np.concatenate([-np.linspace(0.2, 1.0, 33), np.linspace(0.2, 1.0, 33)]):
        for c in np.linspace(-0.5, 0.5, 41):
            if abs(a) + abs(c) > 1.05:
                continue
            Ft = _readout(Zs, a, c)
            al, be = (torch.tensor(a), torch.tensor(c)) if constrained else _ab_closed_form(Ft, Xs)
            loss = float(((Ft - (al * Xs + be)) ** 2).mean())
            if loss < best[0]:
                best = (loss, (a, c, float(al), float(be)))
    a0, c0, al0, be0 = best[1]
    params = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (a0, c0, al0, be0)]
    pa, pc, pal, pbe = params
    opt = torch.optim.LBFGS(params[:2] if constrained else params, lr=1.0, max_iter=300,
                            line_search_fn="strong_wolfe", tolerance_grad=1e-14, tolerance_change=1e-16)

    def closure():
        with torch.enable_grad():
            opt.zero_grad()
            al, be = (pa, pc) if constrained else (pal, pbe)
            loss = ((_readout(Zt, pa, pc) - (al * Xt + be)) ** 2).mean() / varx
            loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        a, c = float(pa), float(pc)
        al, be = (a, c) if constrained else (float(pal), float(pbe))
        per_map = (((_readout(Zt, a, c) - (al * Xt + be)) ** 2).mean(1) / varx).numpy()
    return {"a": a, "c": c, "alpha": al, "beta": be, "interval": [c - abs(a), c + abs(a)],
            "resid": quant(per_map), "constrained": constrained}


def fixed_readout(Z: np.ndarray, X: np.ndarray, varx: float, a: float, c: float, al: float, be: float) -> dict:
    Zt, Xt = torch.as_tensor(Z, dtype=torch.float64), torch.as_tensor(X, dtype=torch.float64)
    with torch.no_grad():
        per_map = (((_readout(Zt, a, c) - (al * Xt + be)) ** 2).mean(1) / varx).numpy()
    return quant(per_map)


# ---------- שגיאת הקיטוע של הקומפוזיציה ----------

def composition_tail(z_outer: np.ndarray, z_inner: np.ndarray, deg: int = 64, n: int = 130) -> np.ndarray:
    """האנרגיה של f∘g מעל דרגה N, בהטלה מדויקת לדרגה 64, לכל זוג."""
    t = np.cos(np.pi * (np.arange(n) + 0.5) / n)
    zi = torch.as_tensor(z_inner, dtype=torch.float64)
    zo = torch.as_tensor(z_outer, dtype=torch.float64)
    y = zi @ torch.as_tensor(C.chebvander(t, M.N), dtype=torch.float64).T          # g בצמתים
    v = E.evaluate(zo, y).numpy()                                                   # f(g(t))
    V = C.chebvander(t, deg)
    w = np.full(deg + 1, 2.0 / n)
    w[0] = 1.0 / n
    coef = (v @ V) * w
    return (coef[:, M.N + 1:] ** 2).sum(1)


# ---------- גרף ----------

def _pick_maps(bank, idx, c9: np.ndarray) -> list[tuple[int, str]]:
    """5 מפות: כמעט־זהות, מתקפלת, ואחת מכל משפחה מונוטונית (A, B, D)."""
    n = idx.shape[0]
    ids = np.concatenate([idx[:, t] for t in range(idx.shape[1])])
    e1 = np.zeros(M.N + 1)
    e1[1] = 1.0
    picks = [(int(np.argmin(np.linalg.norm(c9 - e1, axis=1))), "near-identity")]
    fam = bank.family[ids]
    noninj = (~bank.injective[ids]) & (fam == "C")
    dense = np.linspace(-1, 1, 801)
    tv = np.abs(np.diff(C.chebval(dense, c9.T), axis=1)).sum(1)
    cand = np.flatnonzero(noninj)
    target = np.quantile(tv[cand], 0.9)
    picks.append((int(cand[np.argmin(np.abs(tv[cand] - target))]), "folding (family C)"))
    for f, label in (("A", "saturating (family A)"), ("B", "gamma curve (family B)"), ("D", "soft clip (family D)")):
        picks.append((int(np.flatnonzero(fam == f)[0]), label))
    assert len({p[0] for p in picks}) == len(picks) and all(p[0] < 4 * n for p in picks)
    return picks


def plot_latent_functions(models: dict, Zs: dict, c9: np.ndarray, picks: list, fits: dict, outpath: Path,
                          tag: str = "3b") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    y = np.linspace(-1, 1, 401)
    fig, axes = plt.subplots(len(models), len(picks), figsize=(14, 3.0 * len(models)), sharex=True)
    for r, s in enumerate(models):
        ft = fits[s]
        lo, hi = ft["interval"]
        for col, (j, label) in enumerate(picks):
            ax = axes[r, col]
            SE._style(ax)
            ax.axvspan(max(lo, -1), min(hi, 1), color=SE.GRID, alpha=0.8, linewidth=0,
                       label="fitted sub-interval" if (r, col) == (0, 0) else None)
            ax.plot(y, C.chebval(y, c9[j]), color=SE.INK2, linestyle="--", linewidth=1.2,
                    label="truth P_8 f(y)" if (r, col) == (0, 0) else None)
            ax.plot(y, C.chebval(y, Zs[s][j]), color=SE.SEED_COLORS[r], linewidth=1.8,
                    label=f"latent f~(y), seed {s}" if col == 0 else None)
            ys = y[(y >= lo) & (y <= hi)]
            pred = ft["alpha"] * C.chebval((ys - ft["c"]) / ft["a"], c9[j]) + ft["beta"]
            ax.plot(ys, pred, color="#00b894", linestyle=":", linewidth=2.0,
                    label="alpha*f((y-c)/a)+beta" if (r, col) == (0, 0) else None)
            ax.set_ylim(-1.25, 1.25)
            if r == 0:
                ax.set_title(label, color=SE.INK, fontsize=9, loc="left")
            if r == len(models) - 1:
                ax.set_xlabel("y")
        axes[r, 0].legend(frameon=False, fontsize=7.5, labelcolor=SE.INK2, loc="upper left")
    fig.suptitle(f"Latent functions f~(y) = sum z_k T_k(y) vs truth, {tag} checkpoints "
                 "(grey: fitted sub-interval [c-|a|, c+|a|])", color=SE.INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------- ראשי ----------

@torch.no_grad()
def analyze(models: dict, outdir: Path, tag: str) -> dict:
    test = T.make_test(2000, 300)
    bank, idx, _ = G.make_chains(2000, k_max=4, eps1=1e-3, seed=300)
    c9 = np.concatenate(test.c9)
    X = np.concatenate([SE._np(x) for x in test.xs])
    varx = float(X.var(0).mean())
    Zs = {s: np.concatenate([SE._np(m.encode(x)) for x in test.xs]) for s, m in models.items()}
    out = {"tag": tag, "per_seed": {}, "truth": {}}
    out["truth"]["free"] = subinterval_fit(c9, X, varx, constrained=False)
    n = len(test.xs[0])
    tail_truth = composition_tail(c9[n:2 * n], c9[:n])
    out["truth"]["tail"] = quant(tail_truth / tr_cov(test.truth[1]))
    fits = {}
    for s, Z in Zs.items():
        free = subinterval_fit(Z, X, varx, constrained=False)
        cons = subinterval_fit(Z, X, varx, constrained=True)
        fits[s] = free
        model = models[s]
        dec = SE._np(model.decode(torch.as_tensor(Z, dtype=torch.float32)))
        Zt = torch.as_tensor(Z, dtype=torch.float64)
        pred_x = ((_readout(Zt, free["a"], free["c"]) - free["beta"]) / free["alpha"]).numpy()
        tail = composition_tail(Z[n:2 * n], Z[:n])
        z12 = SE._np(E.compose(torch.as_tensor(Z[n:2 * n]), torch.as_tensor(Z[:n])))
        out["per_seed"][s] = {
            "free": free, "constrained": cons,
            "full_interval_direct": fixed_readout(Z, X, varx, 1.0, 0.0, 1.0, 0.0),
            "full_interval_z2": fixed_readout(Z, X, varx, -1.0, 0.0, -1.0, 0.0),
            "decoder_vs_subinterval_readout": quant(((dec - pred_x) ** 2).mean(1) / varx),
            "tail": quant(tail / tr_cov(z12)),
            "tail_ratio_p50": float(np.median(tail / tr_cov(z12)) / np.median(tail_truth / tr_cov(test.truth[1]))),
            "trcov": float(Z.var(0).sum()), "trcov_truth": float(c9.var(0).sum()),
        }
    picks = _pick_maps(bank, idx, c9)
    out["picks"] = [{"index": j, "label": lab} for j, lab in picks]
    plot_latent_functions(models, Zs, c9, picks, fits, outdir / "latent_functions_diag.png", tag)
    return out


def write_diag_md(d: dict, path: Path) -> None:
    from stage_a.sanity_eval import _e
    L = ["# אבחון: הפונקציות הלטנטיות של 3b", "",
         "השאלה: האם המקודד של 3b למד retract על תת־קטע, `f̃ = φ∘f∘q` עם `φ(y) = a·y + c` ו־`q∘φ = id`? "
         "אם כן, אז `f̃(a·t + c) = a·f(t) + c` על כל [-1,1].", "",
         "ההתאמה גלובלית: ארבעה מספרים לכל זרע, על 8,000 המפות הבודדות בסט המבחן. "
         "השארית היא `mean_t (f̃(a·t + c) − (α·f(t) + β))² / Var(x)` לכל מפה, כמו `e_out`.", "",
         "| | זרע " + " | זרע ".join(d["per_seed"]) + " | אמת `P_8` |",
         "|---|" + "---|" * (len(d["per_seed"]) + 1)]
    ps, tr = d["per_seed"], d["truth"]

    def row(label, fn, truth_cell="–"):
        L.append(f"| {label} | " + " | ".join(fn(ps[s]) for s in ps) + f" | {truth_cell} |")

    row("התאמה חופשית: `a`, ‏`c`", lambda p: f"{p['free']['a']:.3f}, {p['free']['c']:+.3f}",
        f"{tr['free']['a']:.3f}, {tr['free']['c']:+.3f}")
    row("התאמה חופשית: `α`, ‏`β`", lambda p: f"{p['free']['alpha']:.3f}, {p['free']['beta']:+.3f}",
        f"{tr['free']['alpha']:.3f}, {tr['free']['beta']:+.3f}")
    row("תת־הקטע `[c−|a|, c+|a|]`", lambda p: f"[{p['free']['interval'][0]:.3f}, {p['free']['interval'][1]:.3f}]",
        f"[{tr['free']['interval'][0]:.3f}, {tr['free']['interval'][1]:.3f}]")
    row("שארית, התאמה חופשית (חציון / אחוזון 90)",
        lambda p: f"{_e(p['free']['resid']['p50'])} / {_e(p['free']['resid']['p90'])}",
        f"{_e(tr['free']['resid']['p50'])} / {_e(tr['free']['resid']['p90'])}")
    row("שארית, retract מדויק `α = a`, ‏`β = c` (חציון / אחוזון 90)",
        lambda p: f"{_e(p['constrained']['resid']['p50'])} / {_e(p['constrained']['resid']['p90'])}"
                  f" (`a = {p['constrained']['a']:.3f}`, ‏`c = {p['constrained']['c']:+.3f}`)")
    row("קריאה על כל [-1,1], ישירות (חציון)", lambda p: _e(p["full_interval_direct"]["p50"]))
    row("קריאה על כל [-1,1], אחרי Z₂ (חציון)", lambda p: _e(p["full_interval_z2"]["p50"]))
    row("המפענח D מול הקריאה מתת־הקטע (חציון / אחוזון 90)",
        lambda p: f"{_e(p['decoder_vs_subinterval_readout']['p50'])} / {_e(p['decoder_vs_subinterval_readout']['p90'])}")
    row("זנב הקומפוזיציה מעל דרגה 8, `f∘g` (חציון)", lambda p: _e(p["tail"]["p50"]), _e(tr["tail"]["p50"]))
    row("יחס הזנב לאמת (חציונים)", lambda p: f"{p['tail_ratio_p50']:.0f}", "1")
    row("`tr Cov` של הקודים", lambda p: f"{p['trcov']:.3f}", f"{ps[next(iter(ps))]['trcov_truth']:.3f}")
    L += ["", "![הפונקציות הלטנטיות](latent_functions_diag.png)", "",
          "המפות בגרף: " + "; ".join(f"{p['label']} (אינדקס {p['index']})" for p in d["picks"]) + "."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Diagnose the 3b learned latent")
    p.add_argument("--regen", action="store_true")
    a = p.parse_args(argv)
    if a.regen:
        regen_3b()
        return
    set_precision_policy()
    models = {str(s): load_3b(s) for s in (0, 1)}
    d = analyze(models, RES_3B, "3b")
    (RES_3B / "latent_functions_diag.json").write_text(
        json.dumps(_jsonable(d), ensure_ascii=False, indent=1), encoding="utf-8")
    write_diag_md(d, RES_3B / "latent_functions_diag.md")
    print(json.dumps(_jsonable({s: {k: v for k, v in p.items() if k in ("free", "constrained", "tail_ratio_p50")}
                                for s, p in d["per_seed"].items()}), indent=1))


if __name__ == "__main__":
    main()
