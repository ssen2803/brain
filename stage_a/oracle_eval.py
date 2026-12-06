"""הערכת האורקל ושער הכרעה 1 (ספרינט 2).

הרצה:  python -m stage_a.oracle_eval --out results/gate1

סימונים: F_k היא השרשרת האמיתית ak∘…∘a1 (אמת אנליטית), ‏ĉ_k הוא rollout של P_8 a_i
דרך המנוע. כל השגיאות הלטנטיות מנורמלות ב־tr Cov(P_N F_k) על פני הדאטה.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from stage_a import cheb_engine as E
from stage_a import cheb_reference as R
from stage_a import data_gen as G
from stage_a import set_precision_policy

N = 8
K_MAX = 4
BALL = 0.95
GATE = {"P1_median_max": 1e-3, "P1_p90_max": 1e-2, "P2_near_const_max": 0.10,
        "P2_commutator_min": 0.1, "P2_noninjective_min": 0.25}
SWEEP_N = (6, 8, 10, 12, 16)
UNIFORM = np.linspace(-1.0, 1.0, 1025)
NEAR_CONST_STD = 0.05
CHUNK = 1000
QS = (0.5, 0.9, 0.99)


# ---------- כלים ----------

def tr_cov(target: np.ndarray) -> float:
    d = float(target.var(axis=0).sum())
    if not d > 0:
        raise ValueError("target has zero variance across the dataset")
    return d


def sq_err(pred: np.ndarray, target: np.ndarray, denom: float) -> np.ndarray:
    return ((pred - target) ** 2).sum(1) / denom


def sup_on_dense(c: np.ndarray) -> np.ndarray:
    tv = G.TV_DENSE[:, : c.shape[1]]
    out = np.empty(len(c))
    for i in range(0, len(c), 2000):
        out[i:i + 2000] = np.abs(c[i:i + 2000] @ tv.T).max(1)
    return out


def quant(v: np.ndarray) -> dict:
    q = np.quantile(v, QS)
    return {"p50": q[0], "p90": q[1], "p99": q[2], "max": float(np.max(v)), "mean": float(np.mean(v))}


def quant_boot(v: np.ndarray, rng: np.random.Generator, n_boot: int) -> dict:
    out = quant(v)
    idx = rng.integers(len(v), size=(n_boot, len(v)))
    boots = np.quantile(v[idx], QS, axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975], axis=1)
    for name, l, h in zip(("p50", "p90", "p99"), lo, hi):
        out[name + "_ci"] = [l, h]
    return out


# ---------- אמת השרשראות ----------

def chain_truth(bank: G.MapBank, chain_idx: np.ndarray, n_nodes: int = G.N_FULL) -> dict:
    """לכל k: מקדמים (65), אנרגיה מעל 8, זנב התכנסות, רצפת ייצוג sup, std על פני x."""
    B = chain_idx.shape[0]
    nodes = G.first_kind_nodes(n_nodes)
    grid = np.concatenate([nodes, G.DENSE, UNIFORM])
    s1, s2 = n_nodes, n_nodes + G.DENSE.size
    res = {k: {"coef": np.empty((B, G.N_KEEP)), "e8": np.empty(B), "conv": np.empty(B),
               "rep": np.empty(B), "std_x": np.empty(B)} for k in range(1, K_MAX + 1)}
    tv9 = G.TV_DENSE[:, : N + 1]
    for i0 in range(0, B, CHUNK):
        rows = slice(i0, min(i0 + CHUNK, B))
        y = np.broadcast_to(grid, (rows.stop - rows.start, grid.size))
        for t in range(K_MAX):
            y = bank.evaluate(chain_idx[rows, t], y)
            c = G.cheb_coeffs_from_values(y[:, :s1])
            r = res[t + 1]
            r["coef"][rows] = c[:, : G.N_KEEP]
            shape = (c[:, 1:] ** 2).sum(1)
            r["e8"][rows] = (c[:, N + 1:] ** 2).sum(1) / np.maximum(shape, 1e-300)
            r["conv"][rows] = np.abs(c[:, -32:]).max(1)
            r["rep"][rows] = np.abs(y[:, s1:s2] - c[:, : N + 1] @ tv9.T).max(1)
            r["std_x"][rows] = y[:, s2:].std(1)
    return res


def engine_prefix_rollouts(c_maps: np.ndarray, chain_idx: np.ndarray, dtype) -> list[np.ndarray]:
    """ĉ_1..ĉ_4 לפי החוזה: acc = a1, ואז acc = compose(a_t, acc)."""
    cm = torch.tensor(c_maps, dtype=dtype)
    acc = cm[chain_idx[:, 0]]
    outs = [acc]
    for t in range(1, chain_idx.shape[1]):
        acc = E.compose(cm[chain_idx[:, t]], acc)
        outs.append(acc)
    return [o.to(torch.float64).numpy() for o in outs]


# ---------- מדדים ----------

def core_metrics(bank, chain_idx, truth, rng=None, n_boot=0) -> dict:
    """t(k), ‏P2 ומדדים בסיסיים. משמש גם להשוואת ε₁."""
    c9 = bank.c9
    hat32 = engine_prefix_rollouts(c9, chain_idx, torch.float32)
    out = {"t": {}, "t_sup": {}, "near_const": {}, "e8": {}, "rep_sup": {}}
    for k in range(1, K_MAX + 1):
        tgt = truth[k]["coef"][:, : N + 1]
        d = tr_cov(tgt)
        v = sq_err(hat32[k - 1], tgt, d)
        out["t"][k] = quant_boot(v, rng, n_boot) if n_boot else quant(v)
        out["t_sup"][k] = quant(sup_on_dense(hat32[k - 1] - tgt))
        out["near_const"][k] = float(np.mean(truth[k]["std_x"] < NEAR_CONST_STD))
        out["e8"][k] = quant(truth[k]["e8"])
        out["rep_sup"][k] = quant(truth[k]["rep"])
    f, g = chain_idx[:, 1], chain_idx[:, 0]
    fg = bank.evaluate(f, bank.evaluate(g, UNIFORM))
    gf = bank.evaluate(g, bank.evaluate(f, UNIFORM))
    comm = np.sqrt(((fg - gf) ** 2).mean(1)) / np.sqrt((fg ** 2).mean(1))
    out["commutator"] = quant(comm)
    out["noninjective_share"] = float(np.mean(~bank.injective))
    out["noninjective_by_family"] = {fam: float(np.mean(~bank.injective[bank.family == fam]))
                                     for fam in "ABCD"}
    out["_hat32"] = hat32
    return out


def gate_verdict(core: dict) -> dict:
    t4 = core["t"][4]
    checks = {
        "P1_median": (t4["p50"], GATE["P1_median_max"], t4["p50"] <= GATE["P1_median_max"]),
        "P1_p90": (t4["p90"], GATE["P1_p90_max"], t4["p90"] <= GATE["P1_p90_max"]),
        "P2_near_const": (core["near_const"][4], GATE["P2_near_const_max"],
                          core["near_const"][4] <= GATE["P2_near_const_max"]),
        "P2_commutator": (core["commutator"]["p50"], GATE["P2_commutator_min"],
                          core["commutator"]["p50"] >= GATE["P2_commutator_min"]),
        "P2_noninjective": (core["noninjective_share"], GATE["P2_noninjective_min"],
                            core["noninjective_share"] >= GATE["P2_noninjective_min"]),
    }
    p1 = checks["P1_median"][2] and checks["P1_p90"][2]
    p2 = all(v[2] for k, v in checks.items() if k.startswith("P2"))
    return {"checks": {k: {"measured": m, "threshold": th, "pass": bool(ok)}
                       for k, (m, th, ok) in checks.items()},
            "P1": bool(p1), "P2": bool(p2), "pass": bool(p1 and p2)}


def full_metrics(bank, chain_idx, truth, core) -> dict:
    """פירוק, סוגריים, יציאה מכדורים, Lipschitz ובדיקות תקינות (N=8 בלבד)."""
    c9 = bank.c9
    hat64 = engine_prefix_rollouts(c9, chain_idx, torch.float64)
    hat32 = core["_hat32"]
    out = {"t_fp64": {}, "closure": {}, "propagation": {}, "bracketings": {}, "exits": {}}
    B = chain_idx.shape[0]
    for k in range(1, K_MAX + 1):
        tgt = truth[k]["coef"][:, : N + 1]
        d = tr_cov(tgt)
        exact = np.concatenate([R.ref_chain_projection(c9[chain_idx[i:i + CHUNK, :k]])
                                for i in range(0, B, CHUNK)])
        out["t_fp64"][k] = quant(sq_err(hat64[k - 1], tgt, d))
        out["closure"][k] = quant(sq_err(hat64[k - 1], exact, d))
        out["propagation"][k] = quant(sq_err(exact, tgt, d))
        if k >= 3:
            maps = [torch.tensor(c9[chain_idx[:, t]]) for t in range(k)]
            br = [(name, v.numpy()) for name, v in E.all_bracketings(maps)]
            per = {name: quant(sq_err(v, tgt, d)) for name, v in br}
            spread = np.zeros(B)
            for i in range(len(br)):
                for j in range(i + 1, len(br)):
                    spread = np.maximum(spread, sq_err(br[i][1], br[j][1], d))
            out["bracketings"][k] = {"per_bracketing": per, "spread": quant(spread)}

    def exit_entry(c):
        l1, sup = np.abs(c).sum(1), sup_on_dense(c)
        return {"l1_share": float(np.mean(l1 > BALL)), "sup_share": float(np.mean(sup > BALL)),
                "l1": quant(l1), "sup": quant(sup)}

    out["exits"]["P8 f"] = exit_entry(c9)
    for k in range(1, K_MAX + 1):
        out["exits"][f"P8 F{k}"] = exit_entry(truth[k]["coef"][:, : N + 1])
    for k in range(1, K_MAX + 1):
        out["exits"][f"c_hat{k}"] = exit_entry(hat32[k - 1])

    med = {k: core["t"][k]["p50"] for k in range(1, K_MAX + 1)}
    lip = bank.lip_true
    out["lipschitz"] = {
        "true": quant(lip), "bound9": quant(bank.lip_bound9),
        "bound_over_true": quant(bank.lip_bound9 / lip),
        "chain_product": quant(np.prod(lip[chain_idx], axis=1)),
        "mean_L2": float(np.mean(lip ** 2)), "median_L2": float(np.median(lip) ** 2),
        "growth_median_t": {f"{k}->{k + 1}": med[k + 1] / med[k] for k in (2, 3)},
    }
    out["sanity"] = {
        "rollout_contract_maxdiff": float(np.abs(
            E.rollout(torch.tensor(c9[chain_idx])).numpy() - hat64[-1]).max()),
        "t1_fp64_max": out["t_fp64"][1]["max"],
        "unconverged_chains": {k: int(np.sum(truth[k]["conv"] > 1e-13)) for k in truth},
    }
    return out


def sweep_metrics(bank, chain_idx, truth) -> dict:
    """אבחון בלבד: t(k) מול P_N F_k האנליטי, בלי ref_chain_projection (תיקון 3)."""
    out = {}
    for n_deg in SWEEP_N:
        hat = engine_prefix_rollouts(bank.coef[:, : n_deg + 1], chain_idx, torch.float64)
        row = {}
        for k in range(1, K_MAX + 1):
            tgt = truth[k]["coef"][: len(chain_idx), : n_deg + 1]
            v = sq_err(hat[k - 1], tgt, tr_cov(tgt))
            row[k] = {**quant(v), "sup_p50": float(np.median(sup_on_dense(hat[k - 1] - tgt)))}
        out[n_deg] = row
    return out


# ---------- גרפים ----------

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
MARKERS = ["o", "s", "^", "D", "v"]


def _style(ax):
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def make_plots(res: dict, outdir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []
    ks = [2, 3, 4]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, stat, thr, title in ((axes[0], "p50", GATE["P1_median_max"], "median t(k)"),
                                 (axes[1], "p90", GATE["P1_p90_max"], "90th percentile t(k)")):
        _style(ax)
        for i, n_deg in enumerate(SWEEP_N):
            ys = [res["sweep"][n_deg][k][stat] for k in ks]
            ax.plot(ks, ys, color=SERIES[i], marker=MARKERS[i], markersize=6, linewidth=1.5,
                    label=f"N={n_deg}", markeredgecolor="white", markeredgewidth=1)
        ax.axhline(thr, color=INK2, linestyle="--", linewidth=1)
        ax.text(1.95, thr / 1.5, "gate P1 threshold", color=INK2, fontsize=8, va="top")
        ax.set_yscale("log")
        ax.set_xticks(ks)
        ax.set_xlabel("chain length k")
        ax.set_title(title, color=INK, fontsize=10, loc="left")
    axes[0].set_ylabel("normalized latent error")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=9,
               labelcolor=INK2, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Oracle floor vs chain length, by degree N (diagnostic sweep)", color=INK,
                 fontsize=11, y=1.10, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(outdir / "t_vs_k_by_N.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    files.append("t_vs_k_by_N.png")

    lipd = res["_lip_arrays"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    _style(ax)
    lo = max(min(lipd["true"].min(), lipd["bound9"].min()), 1e-2)
    bins = np.logspace(np.log10(lo), np.log10(max(lipd["true"].max(), lipd["bound9"].max())), 60)
    ax.hist(lipd["true"], bins=bins, histtype="step", linewidth=1.5, color=SERIES[0],
            label="true max|f'|")
    ax.hist(lipd["bound9"], bins=bins, histtype="step", linewidth=1.5, color=SERIES[1],
            label="bound sum k^2|c_k| (degree 8)")
    ax.axvline(1.0, color=INK2, linestyle="--", linewidth=1)
    ax.text(0.97, ax.get_ylim()[1] * 0.92, "L = 1", color=INK2, fontsize=8, ha="right")
    ax.set_xscale("log")
    ax.set_xlabel("Lipschitz constant (per map)")
    ax.set_ylabel("maps")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2)
    ax.set_title("Lipschitz constants of single maps", color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(outdir / "lipschitz_hist.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    files.append("lipschitz_hist.png")

    names = list(res["full"]["exits"].keys())
    labels = [n.replace("c_hat", "engine k=").replace("P8 F", "P8 F_k k=").replace("P8 f", "P8 f (maps)")
              for n in names]
    l1 = [100 * res["full"]["exits"][n]["l1_share"] for n in names]
    sup = [100 * res["full"]["exits"][n]["sup_share"] for n in names]
    x = np.arange(len(names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    _style(ax)
    ax.bar(x - w / 2 - 0.01, l1, width=w, color=SERIES[0], label="L1 norm > 0.95", edgecolor="white", linewidth=1)
    ax.bar(x + w / 2 + 0.01, sup, width=w, color=SERIES[1], label="sup norm > 0.95", edgecolor="white", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("share of samples (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper right")
    ax.set_title("Exit rates from the L1 and sup balls (radius 0.95)", color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(outdir / "exit_rates.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    files.append("exit_rates.png")
    return files


# ---------- דוח ----------

def _e(x) -> str:
    return f"{x:.2e}"


def _pct(x) -> str:
    return f"{100 * x:.1f}%"


def _ci(q: dict, name: str) -> str:
    lo, hi = q[name + "_ci"]
    return f"{_e(q[name])} [{_e(lo)}, {_e(hi)}]"


def write_report(res: dict, path: Path) -> None:
    core, full, gate, meta = res["core"], res["full"], res["gate"], res["meta"]
    ok = lambda b: "✅ עובר" if b else "❌ נכשל"
    L = []
    a = L.append
    a("# שער הכרעה 1: רצפת האורקל של מונואיד צ'בישב")
    a("")
    a(f"ריצה: commit `{meta['git_commit'][:10]}`{' (עם שינויים שלא נשמרו)' if meta['git_dirty'] else ''}, "
      f"זרע {meta['seed']}, {meta['n_chains']:,} שרשראות באורך 4 (k=1..4 הן הרישות שלהן), "
      f"N={N}, ‏ε₁ = {meta['eps1']:g}. זמן ריצה: {meta['seconds']:.0f} שניות.")
    a("")
    a("דיוק: המנוע רץ ב־FP32 IEEE. הייחוסים, הפירוק והסריקה רצים ב־FP64.")
    a("")
    a("## הכרעה")
    a("")
    a("| תנאי | סף | נמדד | תוצאה |")
    a("|---|---|---|---|")
    c = gate["checks"]
    a(f"| P1: חציון `t(4)` (FP32) | ≤ {_e(GATE['P1_median_max'])} | {_e(c['P1_median']['measured'])} | {ok(c['P1_median']['pass'])} |")
    a(f"| P1: אחוזון 90 של `t(4)` | ≤ {_e(GATE['P1_p90_max'])} | {_e(c['P1_p90']['measured'])} | {ok(c['P1_p90']['pass'])} |")
    a(f"| P2: שרשראות כמעט קבועות ב־k=4 | ≤ {_pct(GATE['P2_near_const_max'])} | {_pct(c['P2_near_const']['measured'])} | {ok(c['P2_near_const']['pass'])} |")
    a(f"| P2: חציון הקומוטטור היחסי | ≥ {GATE['P2_commutator_min']} | {c['P2_commutator']['measured']:.3f} | {ok(c['P2_commutator']['pass'])} |")
    a(f"| P2: מפות לא חד־חד ערכיות | ≥ {_pct(GATE['P2_noninjective_min'])} | {_pct(c['P2_noninjective']['measured'])} | {ok(c['P2_noninjective']['pass'])} |")
    a("")
    a(f"**שער 1: {'עובר' if gate['pass'] else 'לא עובר'}** (P1: {ok(gate['P1'])}, P2: {ok(gate['P2'])}).")
    a("")
    a("## 1. רצפת האורקל `t(k)`")
    a("")
    a("`t(k)` היא `‖ĉ_k − P_8 F_k‖²` לכל שרשרת, מחולקת ב־`tr Cov(P_8 F_k)` על פני הדאטה. "
      "‏`ĉ_k` הוא ה־rollout של `P_8 a_i` דרך המנוע. בסוגריים מרובעים: רווח bootstrap של 95% "
      f"({meta['n_boot']} דגימות). עמודות ה־sup הן `sup|ĉ_k − P_8 F_k|` על הרשת הצפופה, ביחידות של הפונקציה.")
    a("")
    a("| k | חציון | אחוזון 90 | אחוזון 99 | חציון ב־FP64 | sup: חציון | sup: אחוזון 99 |")
    a("|---|---|---|---|---|---|---|")
    for k in range(1, K_MAX + 1):
        q = core["t"][k]
        a(f"| {k} | {_ci(q, 'p50')} | {_ci(q, 'p90')} | {_ci(q, 'p99')} | {_e(full['t_fp64'][k]['p50'])} | "
          f"{_e(core['t_sup'][k]['p50'])} | {_e(core['t_sup'][k]['p99'])} |")
    a("")
    a("## 2. פירוק הרצפה (N=8, ‏FP64)")
    a("")
    a("- **סגירה:** `ĉ_k` מול ההטלה המדויקת של השרשרת של המפות הקטועות (261 נקודות ב־k=3, ‏2053 ב־k=4). "
      "זו השגיאה שנוצרת רק מהקיטוע בין צעדים.")
    a("- **התפשטות:** ההטלה המדויקת של השרשרת הקטועה מול `P_8 F_k`. "
      "זו ההשפעה של הזנבות של המפות הבודדות לאורך השרשרת.")
    a("- **ייצוג:** `sup|F_k − P_8 F_k|`. זו השגיאה שאף לטנט מדרגה 8 לא יכול לעבור, "
      "והיא רלוונטית לשגיאת הפלט ולא ל־`L_eq`.")
    a("")
    a("| k | סגירה: חציון | סגירה: אחוזון 90 | התפשטות: חציון | התפשטות: אחוזון 90 | ייצוג: חציון | ייצוג: אחוזון 99 |")
    a("|---|---|---|---|---|---|---|")
    for k in range(1, K_MAX + 1):
        cl, pr, rp = full["closure"][k], full["propagation"][k], core["rep_sup"][k]
        a(f"| {k} | {_e(cl['p50'])} | {_e(cl['p90'])} | {_e(pr['p50'])} | {_e(pr['p90'])} | {_e(rp['p50'])} | {_e(rp['p99'])} |")
    a("")
    a("## 3. סדרי סוגריים (FP64)")
    a("")
    for k in (3, 4):
        b = full["bracketings"][k]
        a(f"**k={k}** (הסוגריים הקנוניים של `rollout` הם הימניים־מקוננים):")
        a("")
        a("| סוגריים | חציון | אחוזון 90 | אחוזון 99 |")
        a("|---|---|---|---|")
        for name, q in b["per_bracketing"].items():
            a(f"| `{name}` | {_e(q['p50'])} | {_e(q['p90'])} | {_e(q['p99'])} |")
        s = b["spread"]
        a("")
        a(f"פיזור מקסימלי בין סדרי הסוגריים, באותו נרמול: חציון {_e(s['p50'])}, אחוזון 90 {_e(s['p90'])}, "
          f"אחוזון 99 {_e(s['p99'])}.")
        a("")
    a(f"## 4. יציאה מהכדורים (רדיוס {BALL})")
    a("")
    a("| אובייקט | L1 > 0.95 | sup > 0.95 | L1: חציון / 99 / מקס | sup: חציון / 99 / מקס |")
    a("|---|---|---|---|---|")
    for name, ex in full["exits"].items():
        label = name.replace("c_hat", "ĉ_").replace("P8 F", "P_8 F_").replace("P8 f", "P_8 f (מפות בודדות)")
        a(f"| {label} | {_pct(ex['l1_share'])} | {_pct(ex['sup_share'])} | "
          f"{ex['l1']['p50']:.3f} / {ex['l1']['p99']:.3f} / {ex['l1']['max']:.3f} | "
          f"{ex['sup']['p50']:.3f} / {ex['sup']['p99']:.3f} / {ex['sup']['max']:.3f} |")
    a("")
    lp = full["lipschitz"]
    a("## 5. Lipschitz")
    a("")
    a("| מדד | חציון | אחוזון 90 | אחוזון 99 | מקס |")
    a("|---|---|---|---|---|")
    for key, label in (("true", "`max|f′|` אמיתי, מפה בודדת"), ("bound9", "החסם `Σk²|c_k|` של `P_8 f`"),
                       ("bound_over_true", "יחס חסם / אמיתי"), ("chain_product", "מכפלה לאורך שרשרת של 4")):
        q = lp[key]
        a(f"| {label} | {q['p50']:.3f} | {q['p90']:.3f} | {q['p99']:.3f} | {q['max']:.3f} |")
    a("")
    g = lp["growth_median_t"]
    a(f"גדילת החציון של `t(k)`: פי {g['2->3']:.2f} מ־k=2 ל־3, ופי {g['3->4']:.2f} מ־3 ל־4. "
      f"לשם השוואה, `L²` הממוצע הוא {lp['mean_L2']:.2f}, והחציוני {lp['median_L2']:.2f}.")
    a("")
    a("## 6. בדיקות נגד הצלחה מזויפת")
    a("")
    a("| k | שרשראות כמעט קבועות (`std_x < 0.05`) | אנרגיה מעל דרגה 8: חציון | אחוזון 90 | אחוזון 99 |")
    a("|---|---|---|---|---|")
    for k in range(1, K_MAX + 1):
        e8 = core["e8"][k]
        a(f"| {k} | {_pct(core['near_const'][k])} | {_e(e8['p50'])} | {_e(e8['p90'])} | {_e(e8['p99'])} |")
    a("")
    cm = core["commutator"]
    a(f"קומוטטור יחסי `RMS(a2∘a1 − a1∘a2) / RMS(a2∘a1)` על הזוג הראשון של כל שרשרת: "
      f"חציון {cm['p50']:.3f}, אחוזון 90 {cm['p90']:.3f}, ממוצע {cm['mean']:.3f}.")
    a("")
    nf = core["noninjective_by_family"]
    a(f"מפות לא חד־חד ערכיות: {_pct(core['noninjective_share'])} בסך הכול "
      f"(A {_pct(nf['A'])}, B {_pct(nf['B'])}, C {_pct(nf['C'])}, D {_pct(nf['D'])}).")
    a("")
    a(f"## 7. סריקת N (אבחון בלבד; FP64; {meta['n_sweep']:,} שרשראות)")
    a("")
    a("בסריקה `t(k)` נמדד רק מול האמת האנליטית `P_N F_k`, בלי ייחוסי שרשרת. החוזה נשאר N=8.")
    a("")
    a("| N | `t(2)` חציון | `t(3)` חציון | `t(4)` חציון | `t(4)` אחוזון 90 | `t(4)` אחוזון 99 | sup של `t(4)`: חציון |")
    a("|---|---|---|---|---|---|---|")
    for n_deg, row in res["sweep"].items():
        a(f"| {n_deg} | {_e(row[2]['p50'])} | {_e(row[3]['p50'])} | {_e(row[4]['p50'])} | "
          f"{_e(row[4]['p90'])} | {_e(row[4]['p99'])} | {_e(row[4]['sup_p50'])} |")
    a("")
    cmp_ = res["compare"]
    cc = cmp_["core"]
    a(f"## 8. השוואה ל־ε₁ = {cmp_['eps1']:g} (מידע בלבד)")
    a("")
    a(f"| מדד | ε₁ = {meta['eps1']:g} | ε₁ = {cmp_['eps1']:g} |")
    a("|---|---|---|")
    for k in (2, 3, 4):
        a(f"| חציון `t({k})` | {_e(core['t'][k]['p50'])} | {_e(cc['t'][k]['p50'])} |")
    a(f"| אחוזון 90 של `t(4)` | {_e(core['t'][4]['p90'])} | {_e(cc['t'][4]['p90'])} |")
    a(f"| שרשראות כמעט קבועות ב־k=4 | {_pct(core['near_const'][4])} | {_pct(cc['near_const'][4])} |")
    a(f"| חציון הקומוטטור | {core['commutator']['p50']:.3f} | {cc['commutator']['p50']:.3f} |")
    a(f"| מפות לא חד־חד ערכיות | {_pct(core['noninjective_share'])} | {_pct(cc['noninjective_share'])} |")
    a(f"| שער 1 | {'עובר' if gate['pass'] else 'לא עובר'} | {'עובר' if cmp_['gate']['pass'] else 'לא עובר'} |")
    a("")
    a("## 9. דגימה: שיעורי דחייה לכל משפחה")
    a("")
    a("| ε₁ | משפחה | מפות | ניסיונות | שיעור דחייה | לפי תת־סוג |")
    a("|---|---|---|---|---|---|")
    for eps, stats in ((meta["eps1"], res["rejection"]), (cmp_["eps1"], cmp_["rejection"])):
        for fam, st in stats.items():
            subs = ", ".join(f"{s} {_pct(v['rejection_rate'])}" for s, v in st["by_subtype"].items())
            a(f"| {eps:g} | {fam} | {st['accepted']:,} | {st['attempts']:,} | {_pct(st['rejection_rate'])} | {subs} |")
    a("")
    a("## 10. בדיקות תקינות")
    a("")
    sn = full["sanity"]
    unconv = sum(sn["unconverged_chains"].values())
    a(f"- שרשראות שההתמרה שלהן (1025 נקודות) לא התכנסה, כלומר זנב מעל 1e-13: {unconv} מתוך {K_MAX * meta['n_chains']:,}.")
    a(f"- בדיקה מול 2049 נקודות על {res['conv_check']['n']} שרשראות ב־k=4: הפרש מקסימלי במקדמים "
      f"{_e(res['conv_check']['maxdiff'])}.")
    a(f"- ה־rollout שבמדדים זהה ל־`cheb_engine.rollout` של החוזה: הפרש מקסימלי {_e(sn['rollout_contract_maxdiff'])}.")
    a(f"- `t(1)` ב־FP64 (אמור להיות 0): מקסימום {_e(sn['t1_fp64_max'])}.")
    a("")
    a("## גרפים")
    a("")
    a("לכל גרף יש טבלה מקבילה למעלה: הסריקה בסעיף 7, ‏Lipschitz בסעיף 5, והיציאה מהכדורים בסעיף 4.")
    a("")
    for f, cap in (("t_vs_k_by_N.png", "רצפת האורקל כפונקציה של k לכל N"),
                   ("lipschitz_hist.png", "קבועי Lipschitz של מפות בודדות"),
                   ("exit_rates.png", "שיעורי יציאה מהכדורים")):
        a(f"![{cap}]({f})")
        a("")
    path.write_text("\n".join(L), encoding="utf-8")


# ---------- ראשי ----------

def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def run(out: Path, n_chains: int, n_sweep: int, n_boot: int, seed: int, eps1: float,
        eps1_compare: float) -> dict:
    set_precision_policy()
    t0 = time.time()
    rng = np.random.default_rng([seed, 99])
    bank, chain_idx, rej = G.make_chains(n_chains, K_MAX, eps1=eps1, seed=seed)
    truth = chain_truth(bank, chain_idx)
    core = core_metrics(bank, chain_idx, truth, rng, n_boot)
    full = full_metrics(bank, chain_idx, truth, core)
    n_conv = min(200, n_chains)
    t2049 = chain_truth(bank, chain_idx[:n_conv], n_nodes=2049)
    conv_check = {"n": n_conv, "maxdiff": float(np.abs(t2049[4]["coef"] - truth[4]["coef"][:n_conv]).max())}
    n_sweep = min(n_sweep, n_chains)
    sweep_truth = {k: {"coef": truth[k]["coef"][:n_sweep]} for k in truth}
    sweep = sweep_metrics(bank, chain_idx[:n_sweep], sweep_truth)
    bank2, chain_idx2, rej2 = G.make_chains(n_chains, K_MAX, eps1=eps1_compare, seed=seed)
    core2 = core_metrics(bank2, chain_idx2, chain_truth(bank2, chain_idx2))
    res = {
        "meta": {"git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
                 "seed": seed, "n_chains": n_chains, "n_sweep": n_sweep, "n_boot": n_boot,
                 "eps1": eps1, "N": N, "k_max": K_MAX, "ball_radius": BALL, "gate_thresholds": GATE,
                 "versions": {"python": platform.python_version(), "numpy": np.__version__,
                              "torch": torch.__version__}},
        "gate": gate_verdict(core), "core": core, "full": full, "sweep": sweep,
        "conv_check": conv_check, "rejection": rej,
        "compare": {"eps1": eps1_compare, "core": core2, "gate": gate_verdict(core2), "rejection": rej2},
        "_lip_arrays": {"true": bank.lip_true, "bound9": bank.lip_bound9},
    }
    out.mkdir(parents=True, exist_ok=True)
    res["plots"] = make_plots(res, out)
    res["meta"]["seconds"] = time.time() - t0
    (out / "gate1.json").write_text(json.dumps(_jsonable(res), ensure_ascii=False, indent=1),
                                    encoding="utf-8")
    write_report(res, out / "gate1_report.md")
    return res


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Stage A gate 1: oracle floor evaluation")
    p.add_argument("--out", type=Path, default=Path("results/gate1"))
    p.add_argument("--n-chains", type=int, default=10_000)
    p.add_argument("--n-sweep", type=int, default=2_000)
    p.add_argument("--n-boot", type=int, default=1_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eps1", type=float, default=1e-3)
    p.add_argument("--eps1-compare", type=float, default=5e-3)
    a = p.parse_args(argv)
    res = run(a.out, a.n_chains, a.n_sweep, a.n_boot, a.seed, a.eps1, a.eps1_compare)
    g = res["gate"]
    print(f"gate 1: {'PASS' if g['pass'] else 'FAIL'} (P1 {g['P1']}, P2 {g['P2']}) "
          f"in {res['meta']['seconds']:.0f}s -> {a.out / 'gate1_report.md'}")


if __name__ == "__main__":
    main()
