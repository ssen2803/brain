"""ספרינט 4: הערכה על סט המבחן (k ≤ 6), סטטיסטיקה מזווגת, שער 2, גרפים ודוח.

הרצה (אחרי `sprint4 hpo`, `sprint4 main`, `sprint4 probes`):
    python -m stage_a.eval_sprint4 --out results/sprint4

ההגדרות רשומות מראש ב־docs/specs/2026-12-07-stage-a-sprint4.md (סעיפים 5–7).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from numpy.polynomial import chebyshev as C  # noqa: E402
from scipy import stats as st  # noqa: E402

from stage_a import baselines as B  # noqa: E402
from stage_a import cheb_engine as E  # noqa: E402
from stage_a import data_gen as G  # noqa: E402
from stage_a import git_head, precision_report, set_precision_policy  # noqa: E402
from stage_a import models as M  # noqa: E402
from stage_a import sprint4 as S4  # noqa: E402

KS = (1, 2, 3, 4, 5, 6)
CMP_KS = (2, 3, 4, 6)
RIVALS = ("matrix", "latent_mlp", "additive")
N_BOOT = 10_000
EQUIV = (0.8, 1.25)
ALPHA = 0.05
HORIZON_MAX_EOUT = 0.01            # שגיאה יחסית RMS של 10%
N_TEST, TEST_SEED, K_MAX = 2000, 300, 6
COLORS = {"cheb": "#257de0", "matrix": "#f47230", "latent_mlp": "#00b894", "additive": "#f2a600"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# ---------- סט המבחן ----------

def make_test4(out: Path) -> dict:
    f = out / "data" / "test.npz"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        bank, idx, _ = G.make_chains(N_TEST, k_max=K_MAX, eps1=1e-3, seed=TEST_SEED)
        xs = np.stack([bank.samples64[idx[:, t]] for t in range(K_MAX)])
        y, xk = G.UNIFORM64, []
        for t in range(K_MAX):
            y = bank.evaluate(idx[:, t], y)
            xk.append(y)
        rev12 = bank.evaluate(idx[:, 0], bank.evaluate(idx[:, 1], G.UNIFORM64))   # a1∘a2
        np.savez(f, xs=xs.astype(np.float32), xk=np.stack(xk).astype(np.float32),
                 rev12=rev12.astype(np.float32), c9=np.stack([bank.c9[idx[:, t]] for t in range(K_MAX)]))
    d = np.load(f)
    return {k: d[k] for k in d.files}


def _q(v: torch.Tensor) -> dict:
    a = v.double().cpu().numpy()
    return {"p50": float(np.median(a)), "p90": float(np.quantile(a, 0.9)), "p99": float(np.quantile(a, 0.99)),
            "mean": float(a.mean())}


def _rankme(Z: np.ndarray) -> float:
    s = np.linalg.svd(Z - Z.mean(0), compute_uv=False)
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def _retrieval(pred: torch.Tensor, cand: torch.Tensor) -> dict:
    D = torch.cdist(pred.double(), cand.double(), compute_mode="donot_use_mm_for_euclid_dist")
    rank = (D < D.diagonal()[:, None]).sum(1).double() + 1.0
    return {"H@1": float((rank == 1).double().mean()), "MRR": float((1.0 / rank).mean()),
            "rank_p50": float(rank.median())}


# ---------- הערכה של ריצה ----------

@torch.no_grad()
def oracle_rows(t4: dict, dev) -> dict:
    """אורקל צ'בישב: מקדמי P_8 של הבודדות, rollout במנוע (FP32) ופענוח אנליטי."""
    V64 = torch.tensor(C.chebvander(G.UNIFORM64, M.N), dtype=torch.float32, device=dev)
    c = [torch.tensor(t4["c9"][t], dtype=torch.float32, device=dev) for t in range(K_MAX)]
    out = {}
    for k in KS:
        x = torch.tensor(t4["xk"][k - 1], device=dev)
        e = ((E.rollout(c[:k]) @ V64.T - x) ** 2).mean(1) / x.var(0, unbiased=False).mean()
        out[str(k)] = _q(e)
    return out


@torch.no_grad()
def evaluate_run(model, t4: dict, dev, probe=None, seed: int = 0) -> dict:
    xs = [torch.tensor(t4["xs"][t], device=dev) for t in range(K_MAX)]
    xk = [torch.tensor(t4["xk"][t], device=dev) for t in range(K_MAX)]
    Zs, Zk = [model.encode(x) for x in xs], [model.encode(x) for x in xk]
    gen = torch.Generator().manual_seed(20_000 + seed)
    res = {}
    for k in KS:
        pred, tgt, x = B.rollout(model, Zs[:k]), Zk[k - 1], xk[k - 1]
        varx = x.var(0, unbiased=False).mean()
        out_p, out_t = model.decode(pred), model.decode(tgt)
        e_out = ((out_p - x) ** 2).mean(1) / varx
        reenc = ((out_t - x) ** 2).mean(1) / varx
        trc = tgt.var(0, unbiased=False).sum().clamp_min(1e-30)
        e_lat = ((pred - tgt) ** 2).sum(1) / trc
        m = {"e_out": _q(e_out), "reencode": _q(reenc), "e_lat": _q(e_lat), "R2_eq": 1.0 - float(e_lat.mean())}
        m["ratio_p50"] = m["e_out"]["p50"] / max(m["reencode"]["p50"], 1e-30)
        m["ratio_p90"] = m["e_out"]["p90"] / max(m["reencode"]["p90"], 1e-30)
        if k >= 2:
            m["retrieval_out"] = _retrieval(out_p, x)
            m["retrieval_lat"] = _retrieval(pred, tgt)
        if 2 <= k <= 4:
            delta = pred - tgt
            dn = delta.norm(dim=1)
            ok = dn > 1e-9
            g_err = (out_p - out_t).norm(dim=1)[ok] / dn[ok]
            cov = torch.cov(tgt.double().T.cpu()) + 1e-10 * torch.eye(tgt.shape[1], dtype=torch.float64)
            u = torch.randn(len(tgt), tgt.shape[1], generator=gen, dtype=torch.float64) @ torch.linalg.cholesky(cov).T
            u = u.float().to(dev)
            u = u / u.norm(dim=1, keepdim=True) * dn[:, None]
            g_rnd = (model.decode(tgt + u) - out_t).norm(dim=1)[ok] / dn[ok]
            m["routing"] = {"gain_err_p50": float(g_err.median()), "gain_rand_p50": float(g_rnd.median()),
                            "quotient": float(g_err.median() / g_rnd.median()), "n": int(ok.sum())}
        if k in (3, 4):
            br = [v for _, v in B.all_bracketings(model, Zs[:k])]
            spread = torch.zeros(len(tgt), device=dev)
            for i in range(len(br)):
                for j in range(i + 1, len(br)):
                    spread = torch.maximum(spread, ((br[i] - br[j]) ** 2).sum(1) / trc)
            m["bracket_spread"] = _q(spread)
        if probe is not None:
            e_pr = ((probe(pred) - x) ** 2).mean(1) / varx
            m["probe"] = {"e_out_p50": float(e_pr.median()), "ratio_to_D": float(e_pr.median() / e_out.median())}
        res[str(k)] = m
    Zall = torch.cat(Zs).double().cpu().numpy()
    lat_c = (model.compose(Zs[1], Zs[0]) - model.compose(Zs[0], Zs[1])).norm(dim=1).double().cpu().numpy()
    true_c = (xk[1] - torch.tensor(t4["rev12"], device=dev)).norm(dim=1).double().cpu().numpy()
    trcov = float(Zall.var(0).sum())
    dash = {"rankme": _rankme(Zall), "tr_cov": trcov,
            "commutator_rel_p50": float(np.median(lat_c) / np.sqrt(trcov)),
            "commutator_spearman": (float(st.spearmanr(lat_c, true_c).statistic) if lat_c.max() > 0 else None)}
    return {"k": res, "dash": dash}


def train_summary(h: dict) -> dict:
    s = h["summary"]
    return {"best_step": h["best_step"], "drift": h["drift"], "seconds": h["seconds"],
            "clip_rate_after_warmup": s["clip_rate_after_warmup"], "n_spikes": s["n_spikes"],
            "val_at_best": h["val_at_best"], "val_end": h["val_end"],
            "val_curve": [(r["step"], r["eq"], r["comp"]) for r in h["val"]]}


# ---------- סטטיסטיקה ----------

def iqm(x, axis=None):
    return st.trim_mean(x, 0.25, axis=axis)


def boot_ci(x: np.ndarray, fn, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (N_BOOT, len(x)))
    v = fn(x[idx], axis=1)
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def summarize(x) -> dict:
    x = np.asarray(x, dtype=float)
    return {"values": x.tolist(), "iqm": float(iqm(x)), "iqm_ci": boot_ci(x, iqm),
            "median": float(np.median(x)), "median_ci": boot_ci(x, np.median)}


def paired(b: np.ndarray, c: np.ndarray, log: bool, lower_better: bool = True) -> dict:
    b, c = np.asarray(b, float), np.asarray(c, float)
    d = np.log(b) - np.log(c) if log else b - c
    if np.all(d == 0):
        p, method = 1.0, "all-zero"
    else:
        exact = np.all(d != 0) and len(np.unique(np.abs(d))) == len(d)
        method = "exact" if exact else "auto"
        p = float(st.wilcoxon(d, alternative="two-sided", method=method).pvalue)
    med = float(np.median(d))
    ci = boot_ci(d, np.median)
    better = int((d > 0).sum()) if lower_better else int((d < 0).sum())   # זרעים שבהם צ'בישב טוב יותר
    out = {"d": d.tolist(), "median_d": med, "median_d_ci": ci, "p": p, "method": method, "cheb_better": better}
    if log:
        out["ratio"], out["ratio_ci"] = float(np.exp(med)), [float(np.exp(ci[0])), float(np.exp(ci[1]))]
    return out


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    adj, run, m = np.empty(len(ps)), 0.0, len(ps)
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj.tolist()


def classify(p_holm: float, cmp: dict) -> str:
    if p_holm < ALPHA:
        return "win" if cmp["median_d"] > 0 else "loss"
    lo, hi = cmp["ratio_ci"]
    return "tie" if EQUIV[0] <= lo and hi <= EQUIV[1] else "inconclusive"


def family(R: dict, get, log: bool, lower_better: bool) -> dict:
    """Wilcoxon מזווג + Holm על 3 יריבים × k ∈ {2, 3, 4, 6}."""
    rows = {}
    for r in RIVALS:
        for k in CMP_KS:
            b = np.array([get(R[r][s], k) for s in sorted(R[r], key=int)])
            c = np.array([get(R["cheb"][s], k) for s in sorted(R["cheb"], key=int)])
            rows[f"{r}|{k}"] = paired(b, c, log, lower_better)
    keys = list(rows)
    for key, ph in zip(keys, holm([rows[k]["p"] for k in keys])):
        rows[key]["p_holm"] = ph
        if log:
            rows[key]["class"] = classify(ph, rows[key])
    return rows


def horizon(eout_p50: dict) -> int:
    h = 0
    for k in KS:
        if eout_p50[k] < HORIZON_MAX_EOUT:
            h = k
        else:
            break
    return h


def build_stats(R: dict) -> dict:
    S = {"per_model": {}}
    getters = {"e_out_p50": lambda r, k: r["k"][str(k)]["e_out"]["p50"],
               "e_out_p90": lambda r, k: r["k"][str(k)]["e_out"]["p90"],
               "e_out_p99": lambda r, k: r["k"][str(k)]["e_out"]["p99"],
               "ratio_p50": lambda r, k: r["k"][str(k)]["ratio_p50"],
               "reencode_p50": lambda r, k: r["k"][str(k)]["reencode"]["p50"],
               "e_lat_p50": lambda r, k: r["k"][str(k)]["e_lat"]["p50"],
               "R2_eq": lambda r, k: r["k"][str(k)]["R2_eq"]}
    for m in B.NAMES:
        seeds = sorted(R[m], key=int)
        pm = {name: {str(k): summarize([g(R[m][s], k) for s in seeds]) for k in KS} for name, g in getters.items()}
        for sp in ("out", "lat"):
            for met in ("H@1", "MRR"):
                pm[f"{met}_{sp}"] = {str(k): summarize([R[m][s]["k"][str(k)][f"retrieval_{sp}"][met] for s in seeds])
                                     for k in KS if k >= 2}
        pm["bracket_spread_p50"] = {str(k): summarize([R[m][s]["k"][str(k)]["bracket_spread"]["p50"] for s in seeds])
                                    for k in (3, 4)}
        pm["routing_quotient"] = {str(k): summarize([R[m][s]["k"][str(k)]["routing"]["quotient"] for s in seeds])
                                  for k in (2, 3, 4)}
        hz = [horizon({k: R[m][s]["k"][str(k)]["e_out"]["p50"] for k in KS}) for s in seeds]
        pm["horizon"] = {"values": hz, "median": float(np.median(hz)), "min": int(min(hz)), "max": int(max(hz))}
        for key in ("rankme", "tr_cov", "commutator_rel_p50"):
            pm[key] = summarize([R[m][s]["dash"][key] for s in seeds])
        sp = [R[m][s]["dash"]["commutator_spearman"] for s in seeds]
        pm["commutator_spearman"] = summarize(sp) if all(v is not None for v in sp) else None
        S["per_model"][m] = pm
    S["primary"] = family(R, getters["e_out_p50"], log=True, lower_better=True)
    S["secondary_ratio"] = family(R, getters["ratio_p50"], log=True, lower_better=True)
    S["secondary_h1"] = family(R, lambda r, k: r["k"][str(k)]["retrieval_out"]["H@1"], log=False, lower_better=False)
    vs = {k: S["primary"][f"matrix|{k}"]["class"] for k in CMP_KS}
    S["gate2"] = {"vs_matrix": vs, "verdict": vs[3] if vs[3] == vs[4] else "mixed",
                  "all": {key: row["class"] for key, row in S["primary"].items()}}
    return S


# ---------- גרפים ----------

def _style(ax, ylog=True):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if ylog:
        ax.set_yscale("log")


def _dots(ax, xs_center, vals_by_x, color, offset, label, line=True):
    rng = np.random.default_rng(0)
    iq = []
    for xc, vals in zip(xs_center, vals_by_x):
        v = np.asarray(vals, float)
        jitter = rng.uniform(-0.035, 0.035, len(v))
        ax.scatter(xc + offset + jitter, v, s=16, color=color, alpha=0.75, linewidths=0, zorder=3)
        iq.append(iqm(v))
    if line:
        ax.plot(np.asarray(xs_center) + offset, iq, color=color, linewidth=2, zorder=4, label=label,
                marker="D", markersize=5, markeredgecolor="white", markeredgewidth=1)
    return iq


def plot_eout(R, oracle, f: Path):
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    _style(ax)
    for i, m in enumerate(B.NAMES):
        seeds = sorted(R[m], key=int)
        _dots(ax, KS, [[R[m][s]["k"][str(k)]["e_out"]["p50"] for s in seeds] for k in KS],
              COLORS[m], (i - 1.5) * 0.16, B.LABELS[m])
    ax.plot(KS, [oracle[str(k)]["p50"] for k in KS], color=INK2, linestyle="--", linewidth=1.5,
            label="Chebyshev oracle (P_8 codes, exact engine)", zorder=2)
    ax.axhline(HORIZON_MAX_EOUT, color=AXIS, linestyle=":", linewidth=1.5, zorder=1)
    ax.text(6.45, HORIZON_MAX_EOUT, "horizon threshold\n(10% RMS)", color=INK2, fontsize=8, va="center")
    ax.set_xticks(KS)
    ax.set_xlim(0.5, 7.2)
    ax.set_xlabel("chain length k (k=1 reconstruction, k=2 in-distribution, k>=3 zero-shot)", color=INK, fontsize=10)
    ax.set_ylabel("median e_out over 2,000 test chains", color=INK, fontsize=10)
    ax.set_title("Output error per seed (dots) and IQM over 10 seeds (line)", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(f, dpi=150)
    plt.close(fig)


def plot_paired(R, S, f: Path):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6), sharey=True)
    for ax, r in zip(axes, RIVALS):
        _style(ax)
        ax.axhspan(*EQUIV, color=GRID, alpha=0.6, zorder=0)
        ax.axhline(1.0, color=AXIS, linewidth=1.2, zorder=1)
        for j, k in enumerate(CMP_KS):
            row = S["primary"][f"{r}|{k}"]
            v = np.exp(np.asarray(row["d"]))
            jitter = np.random.default_rng(k).uniform(-0.08, 0.08, len(v))
            ax.scatter(j + jitter, v, s=18, color=COLORS[r], alpha=0.8, linewidths=0, zorder=3)
            lo, hi = row["ratio_ci"]
            ax.errorbar(j + 0.22, row["ratio"], yerr=[[row["ratio"] - lo], [hi - row["ratio"]]], fmt="D",
                        color=INK, markersize=5, capsize=3, linewidth=1.2, zorder=4)
        ax.set_xticks(range(len(CMP_KS)))
        rows = [S["primary"][f"{r}|{k}"] for k in CMP_KS]
        ax.set_xticklabels([f"k={k}\n{row['class']}\np_Holm={row['p_holm']:.3g}" for k, row in zip(CMP_KS, rows)],
                           fontsize=8)
        ax.set_title(f"{B.LABELS[r]} / Chebyshev", color=INK, fontsize=10, loc="left")
    axes[0].set_ylabel("e_out ratio, paired by seed (>1: Chebyshev better)", color=INK, fontsize=9.5)
    fig.suptitle("Paired ratios per seed (dots), median ratio with 95% bootstrap CI (black), "
                 "equivalence band [0.8, 1.25] (grey); class and Holm-adjusted p under each k",
                 color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f, dpi=150)
    plt.close(fig)


def plot_metric(R, getter, ks, ylabel, title, f: Path, ylog=True):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    _style(ax, ylog)
    for i, m in enumerate(B.NAMES):
        seeds = sorted(R[m], key=int)
        _dots(ax, ks, [[getter(R[m][s], k) for s in seeds] for k in ks], COLORS[m], (i - 1.5) * 0.16, B.LABELS[m])
    ax.set_xticks(ks)
    ax.set_xlabel("chain length k", color=INK, fontsize=10)
    ax.set_ylabel(ylabel, color=INK, fontsize=10)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(f, dpi=150)
    plt.close(fig)


def plot_curves(R, f: Path):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
    for ax, m in zip(axes, B.NAMES):
        _style(ax)
        for s in sorted(R[m], key=int):
            cur = np.asarray(R[m][s]["train"]["val_curve"])
            ax.plot(cur[:, 0], cur[:, 1], color=COLORS[m], linewidth=1, alpha=0.7)
        ax.set_title(B.LABELS[m], color=INK, fontsize=10, loc="left")
        ax.set_xlabel("step", color=INK, fontsize=9)
    axes[0].set_ylabel("validation L_eq (k=2)", color=INK, fontsize=10)
    fig.suptitle("Validation L_eq during training, one line per seed", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f, dpi=150)
    plt.close(fig)


# ---------- דוח ----------

CLASS_HE = {"win": "צ'בישב מנצח", "loss": "צ'בישב מפסיד", "tie": "שוויון (שקילות)",
            "inconclusive": "לא מוכרע", "mixed": "מעורב"}


def _e(v):
    return f"{v:.2e}"


def _ci(s: dict, key="iqm", fmt=_e) -> str:
    return f"{fmt(s[key])} [{fmt(s[key + '_ci'][0])}, {fmt(s[key + '_ci'][1])}]"


def write_report(out: Path, rep: dict) -> None:
    S, R, meta = rep["stats"], rep["runs"], rep["meta"]
    pm = S["per_model"]
    L = []
    a = L.append
    a("# ספרינט 4: השוואה מבוקרת בין ארבע אלגברות לטנטיות")
    a("")
    a(f"commit `{meta['commit']}`. ‏{meta['precision'].get('device_name', 'CPU')}, `torch {meta['precision']['torch']}`, "
      f"CUDA {meta['precision'].get('cuda')}, FP32 IEEE, TF32 כבוי, אלגוריתמים דטרמיניסטיים. "
      f"10 זרעים מזווגים × 4 מודלים, 30,000 צעדים. סט מבחן: {N_TEST:,} שרשראות, k ≤ {K_MAX}.")
    a("")
    a("הרישום מראש: `docs/specs/2026-12-07-stage-a-sprint4.md`. ההיפר־פרמטרים המוקפאים: `docs/specs/sprint4_hpo_frozen.md`.")
    a("")
    g = S["gate2"]
    a("## שער הכרעה 2")
    a("")
    a(f"**פסיקה: {CLASS_HE[g['verdict']]}** (צ'בישב מול Matrix 3×3 ב־k = 3 וב־k = 4, על חציון `e_out`).")
    a("")
    a("| יריב | k | יחס מזווג חציוני (יריב ÷ צ'בישב) [95% CI] | צ'בישב טוב יותר | p (Wilcoxon) | p מתוקן Holm | סיווג |")
    a("|---|---|---|---|---|---|---|")
    for r in RIVALS:
        for k in CMP_KS:
            row = S["primary"][f"{r}|{k}"]
            bold = "**" if r == "matrix" and k in (3, 4) else ""
            a(f"| {B.LABELS[r]} | {k} | {row['ratio']:.3f} [{row['ratio_ci'][0]:.3f}, {row['ratio_ci'][1]:.3f}] | "
              f"{row['cheb_better']}/10 | {row['p']:.4f} | {row['p_holm']:.4f} | {bold}{CLASS_HE[row['class']]}{bold} |")
    a("")
    a("יחס מעל 1: שגיאת היריב גבוהה משל צ'בישב. משפחת Holm: 12 מבחנים. שוויון דורש רווח סמך כולו בתוך [0.8, 1.25].")
    a("")
    a("## 0. בדיקות וסביבה")
    a("")
    a(f"`pytest stage_a/tests`: **{meta['pytest']}**.")
    a("")
    a(f"זמן ההערכה: {meta['eval_seconds']:.0f} שניות. זמן אימון ממוצע לריצה: "
      + ", ".join(f"{B.LABELS[m]} {np.mean([R[m][s]['train']['seconds'] for s in R[m]]) / 60:.1f} דק'" for m in B.NAMES) + ".")
    a("")
    a("## 1. הוגנות: פרמטרים ו־FLOPs")
    a("")
    a("| מודל | מקודד | מפענח | מרכיב | סה\"כ | יחס ל־Chebyshev | FLOPs להרכבה |")
    a("|---|---|---|---|---|---|---|")
    for m in B.NAMES:
        p, fl = rep["params"][m], rep["flops"][m]
        a(f"| {B.LABELS[m]} | {p['encoder']:,} | {p['decoder']:,} | {p['composer']:,} | {p['total']:,} | "
          f"{p['total'] / rep['params']['cheb']['total']:.3f} | {fl['total']:,} |")
    a("")
    a("## 2. ההיפר־פרמטרים שנבחרו")
    a("")
    a("| מודל | קונפיגורציה | lr | λ_eq | λ_reg | יש כשירה | drift בזרעים 0 / 1 |")
    a("|---|---|---|---|---|---|---|")
    for m in B.NAMES:
        s = rep["hpo"][m]
        row = s["rows"][s["chosen"]]
        cfg = R[m]["0"]["train"]
        full = rep["frozen_full"][m]
        a(f"| {B.LABELS[m]} | c{s['chosen']} | {full['lr']:g} | {full['lam_eq']:g} | {full['lam_reg']:g} | "
          f"{'כן' if s['any_eligible'] else 'לא'} | " + " / ".join(f"{d:.2f}" for d in row["drift"]) + " |")
        del cfg
    a("")
    a("## 3. שגיאת הפלט (המדד הראשי)")
    a("")
    a("IQM על 10 זרעים של חציון `e_out(k)` [95% CI ב־bootstrap]. השורה האחרונה: אורקל צ'בישב (רצפת הייצוג, לא מודל).")
    a("")
    a("| מודל | " + " | ".join(f"k={k}" for k in KS) + " |")
    a("|---|" + "---|" * len(KS))
    for m in B.NAMES:
        a(f"| {B.LABELS[m]} | " + " | ".join(_ci(pm[m]["e_out_p50"][str(k)]) for k in KS) + " |")
    a("| אורקל צ'בישב | " + " | ".join(_e(rep["oracle"][str(k)]["p50"]) for k in KS) + " |")
    a("")
    a("זנבות: IQM של אחוזון 90 ושל אחוזון 99 של `e_out`.")
    a("")
    a("| מודל | " + " | ".join(f"k={k}: p90 / p99" for k in CMP_KS) + " |")
    a("|---|" + "---|" * len(CMP_KS))
    for m in B.NAMES:
        a(f"| {B.LABELS[m]} | " + " | ".join(f"{_e(pm[m]['e_out_p90'][str(k)]['iqm'])} / {_e(pm[m]['e_out_p99'][str(k)]['iqm'])}"
                                       for k in CMP_KS) + " |")
    a("")
    a("![e_out](e_out_by_k.png)")
    a("")
    a("![paired](paired_ratios.png)")
    a("")
    a("## 4. משפחות משניות")
    a("")
    for title, fam, unit in (("`e_out / re-encode` (יחס החציונים)", "secondary_ratio", "ratio"),
                             ("H@1 במרחב הפלט (גבוה = טוב)", "secondary_h1", "diff")):
        a(f"**{title}.** Holm על 12 מבחנים.")
        a("")
        a("| יריב | " + " | ".join(f"k={k}" for k in CMP_KS) + " |")
        a("|---|" + "---|" * len(CMP_KS))
        for r in RIVALS:
            cells = []
            for k in CMP_KS:
                row = S[fam][f"{r}|{k}"]
                eff = f"×{row['ratio']:.2f}" if unit == "ratio" else f"Δ={row['median_d']:+.3f}"
                cells.append(f"{eff}, {row['cheb_better']}/10, p_Holm={row['p_holm']:.3f}")
            a(f"| {B.LABELS[r]} | " + " | ".join(cells) + " |")
        a("")
    a("IQM של `e_out / re-encode`:")
    a("")
    a("| מודל | " + " | ".join(f"k={k}" for k in KS[1:]) + " |")
    a("|---|" + "---|" * len(KS[1:]))
    for m in B.NAMES:
        a(f"| {B.LABELS[m]} | " + " | ".join(_ci(pm[m]["ratio_p50"][str(k)], fmt=lambda v: f"{v:.2f}") for k in KS[1:]) + " |")
    a("")
    a("![ratio](reencode_ratio.png)")
    a("")
    a("## 5. דירוג ושליפה")
    a("")
    a("IQM על 10 זרעים. שליפה מבין 2,000 המטרות של אותו k.")
    a("")
    a("| מודל | מרחב | " + " | ".join(f"k={k}: H@1 / MRR" for k in KS[1:]) + " |")
    a("|---|---|" + "---|" * len(KS[1:]))
    for m in B.NAMES:
        for sp, he in (("out", "פלט"), ("lat", "לטנט")):
            a(f"| {B.LABELS[m]} | {he} | " + " | ".join(
                f"{pm[m][f'H@1_{sp}'][str(k)]['iqm']:.3f} / {pm[m][f'MRR_{sp}'][str(k)]['iqm']:.3f}" for k in KS[1:]) + " |")
    a("")
    a("![retrieval](retrieval.png)")
    a("")
    a("## 6. אופק ההרכבה")
    a("")
    a("ה־k הגדול ביותר שבו לכל `j ≤ k` חציון `e_out(j) < 0.01` (שגיאה יחסית RMS < 10%).")
    a("")
    a("| מודל | חציון | טווח | לכל זרע (0–9) |")
    a("|---|---|---|---|")
    for m in B.NAMES:
        h = pm[m]["horizon"]
        a(f"| {B.LABELS[m]} | {h['median']:g} | {h['min']}–{h['max']} | {', '.join(str(v) for v in h['values'])} |")
    a("")
    a("## 7. מדדים פנימיים לאלגברה")
    a("")
    a("| מודל | R²_eq: " + " / ".join(f"k={k}" for k in (2, 3, 4, 6)) + " | e_lat חציון: k=4 | פיזור סוגריים חציון: k=3 / k=4 |")
    a("|---|---|---|---|")
    for m in B.NAMES:
        a(f"| {B.LABELS[m]} | " + " / ".join(f"{pm[m]['R2_eq'][str(k)]['iqm']:.4f}" for k in (2, 3, 4, 6)) + " | "
          f"{_e(pm[m]['e_lat_p50']['4']['iqm'])} | {_e(pm[m]['bracket_spread_p50']['3']['iqm'])} / "
          f"{_e(pm[m]['bracket_spread_p50']['4']['iqm'])} |")
    a("")
    a("## 8. לוח קריסה, ניתוב ו־probe")
    a("")
    a("| מודל | RankMe | tr Cov | Spearman לקומוטטור | קומוטטור יחסי (חציון) | מנת ניתוב k=2 / 3 / 4 |")
    a("|---|---|---|---|---|---|")
    for m in B.NAMES:
        sp = pm[m]["commutator_spearman"]
        spt = f"{sp['iqm']:.4f}" if sp else "– (קומוטטיבי מבנית)"
        a(f"| {B.LABELS[m]} | {pm[m]['rankme']['iqm']:.3f} | {pm[m]['tr_cov']['iqm']:.3f} | "
          f"{spt} | {pm[m]['commutator_rel_p50']['iqm']:.4f} | "
          + " / ".join(f"{pm[m]['routing_quotient'][str(k)]['iqm']:.3f}" for k in (2, 3, 4)) + " |")
    a("")
    a("IQM על 10 זרעים. מנת ניתוב ≪ 1: המפענח מדכא את כיווני שגיאת האלגברה ביחס לכיוון אקראי באותה נורמה.")
    a("")
    a("probe (MLP ‏512×3 על E קפוא): `e_out(k)` של ה־probe ÷ של D.")
    a("")
    a("| מודל | זרע | " + " | ".join(f"k={k}" for k in CMP_KS) + " |")
    a("|---|---|" + "---|" * len(CMP_KS))
    for m in B.NAMES:
        for s in ("0", "1"):
            if "probe" in R[m][s]["k"]["2"]:
                a(f"| {B.LABELS[m]} | {s} | " + " | ".join(f"{R[m][s]['k'][str(k)]['probe']['ratio_to_D']:.3f}" for k in CMP_KS) + " |")
    a("")
    a("## 9. יציבות אימון")
    a("")
    a("| מודל | drift (חציון, מקסימום) | זרעים עם drift > 3 | צעד checkpoint (חציון, טווח) | clipping אחרי warmup (חציון) | קפיצות (חציון) |")
    a("|---|---|---|---|---|---|")
    for m in B.NAMES:
        tr = [R[m][s]["train"] for s in sorted(R[m], key=int)]
        dr = np.array([t["drift"] for t in tr])
        bs = np.array([t["best_step"] for t in tr])
        a(f"| {B.LABELS[m]} | {np.median(dr):.2f}, {dr.max():.2f} | {int((dr > 3).sum())} | {np.median(bs):.0f}, "
          f"{bs.min()}–{bs.max()} | {np.median([t['clip_rate_after_warmup'] for t in tr]):.1%} | "
          f"{np.median([t['n_spikes'] for t in tr]):.0f} |")
    a("")
    a("![curves](val_curves.png)")
    a("")
    (out / "sprint4_report.md").write_text("\n".join(L), encoding="utf-8")


# ---------- ראשי ----------

def run_pytest() -> str:
    r = subprocess.run([sys.executable, "-m", "pytest", "stage_a/tests", "-q", "-p", "no:cacheprovider"],
                       cwd=S4.ROOT, capture_output=True, text=True)
    lines = [ln for ln in r.stdout.strip().splitlines() if "passed" in ln or "failed" in ln]
    return lines[-1].strip("= ") if lines else f"pytest exit {r.returncode}"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Stage A sprint 4: evaluation and report")
    p.add_argument("--out", type=Path, default=Path("results/sprint4"))
    p.add_argument("--skip-pytest", action="store_true")
    a = p.parse_args(argv)
    out = a.out if a.out.is_absolute() else S4.ROOT / a.out
    set_precision_policy()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    t4 = make_test4(out)
    man = S4.main_manifest(out)
    probe_cfg = S4.Config4()
    R, params = {}, {}
    for m in B.NAMES:
        R[m] = {}
        for s in S4.MAIN_SEEDS:
            tag = man[m][s]
            model, ck = S4.load_model(out, tag, str(dev))
            params[m] = B.param_counts(model)
            probe = None
            pf = S4.run_dir(out, f"probes/{m}/s{s}") / "probe.pt"
            if pf.exists():
                pk = torch.load(pf, map_location=dev, weights_only=True)
                probe = M.LearnedDecoder(width=probe_cfg.probe_width, depth=probe_cfg.probe_depth).to(dev)
                probe.load_state_dict(pk["state_dict"])
                probe.eval()
            r = evaluate_run(model, t4, dev, probe, seed=s)
            r["train"] = train_summary(S4.load_hist(out, tag))
            r["tag"] = tag
            R[m][str(s)] = r
            print(f"evaluated {m} seed {s}: e_out(4) p50 {r['k']['4']['e_out']['p50']:.3e}", flush=True)
    oracle = oracle_rows(t4, dev)
    S = build_stats(R)
    sel = json.loads((out / "hpo" / "hpo_selection.json").read_text(encoding="utf-8"))
    from dataclasses import asdict
    rep = {"meta": {"commit": git_head(), "precision": precision_report(),
                    "pytest": "skipped" if a.skip_pytest else run_pytest(), "eval_seconds": time.time() - t0,
                    "n_test": N_TEST, "k_max": K_MAX, "test_seed": TEST_SEED},
           "params": params, "flops": {m: B.compose_flops(m) for m in B.NAMES}, "hpo": sel,
           "frozen_full": {m: asdict(S4.base_config(m, **sel[m]["overrides"])) for m in B.NAMES},
           "oracle": oracle, "runs": R, "stats": S}
    plot_eout(R, oracle, out / "e_out_by_k.png")
    plot_paired(R, S, out / "paired_ratios.png")
    plot_metric(R, lambda r, k: r["k"][str(k)]["ratio_p50"], KS[1:], "e_out / re-encode (ratio of medians)",
                "Composition error relative to the re-encode floor, per seed (dots) and IQM (line)",
                out / "reencode_ratio.png")
    plot_metric(R, lambda r, k: r["k"][str(k)]["retrieval_out"]["H@1"], KS[1:], "H@1 among 2,000 targets (output space)",
                "Retrieval of the correct composite, per seed (dots) and IQM (line)", out / "retrieval.png", ylog=False)
    plot_curves(R, out / "val_curves.png")
    (out / "sprint4.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    write_report(out, rep)
    print(f"gate 2 verdict: {S['gate2']['verdict']} {S['gate2']['vs_matrix']} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
