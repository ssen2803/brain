"""אבחון retract פוסט־הוק על 10 ה־checkpoints של Chebyshev (c5) מספרינט 4. קריאה בלבד, בלי אימון.

הרצה:
    python -m stage_a.retract_posthoc                 # כותב ל־results/sprint4/

השאלה: האם `lambda_reg = 0.01`, ‏`lambda_eq = 3` סגרו את ה־retract על תת־קטע שנמצא ב־3b וב־3b-v2,
והאם זה מסביר את הצניחה בפיזור הסוגריים. המדידה על 8,000 המפות הבודדות של סט המבחן
`make_test(2000, 300)`, אותו סט שעליו נמדד 3b-v2, כך שההשוואה היא על אותן מפות בדיוק.

כללי הקריאה נקבעו לפני ההרצה (`RULES`):
    נסגר    ← חציון |a| ≥ 0.95 וגם חציון המרחק ל־P_8 אחרי Z₂ גלובלי ≤ 0.05
    הצטמצם  ← לא נסגר, אבל חציון |a| גדול מה־|a| הגדול מבין שני זרעי 3b-v2
    נשאר    ← אחרת
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from stage_a import baselines as B
from stage_a import cheb_engine as E
from stage_a import data_gen as G
from stage_a import diag_latent as DL
from stage_a import git_head, precision_report, set_precision_policy
from stage_a import sanity_eval as SE
from stage_a import sanity_eval_3b as SE3
from stage_a import sprint4 as S4
from stage_a import train_sanity as T
from stage_a.oracle_eval import _jsonable, quant, sq_err, tr_cov

OUT = S4.ROOT / "results" / "sprint4"
REF_V2 = S4.ROOT / "results" / "sanity_3b_v2" / "sanity_3b_v2.json"
TEST_N, TEST_SEED = 2000, 300
RULES = {"closed_abs_a_min": 0.95, "closed_dist_z2_max": 0.05}
HAND_MARK = "<!-- פרשנות ידנית: נשמרת בהרצה חוזרת -->"
VERDICT_HE = {"closed": "נסגר", "narrowed": "הצטמצם", "persists": "נשאר"}


# ---------- עזרים ----------

def energy_deg2plus(Z: np.ndarray) -> float:
    """ממוצע על המפות של Σ_{k≥2} c_k² / Σ_{k≥1} c_k² (אותה הגדרה כמו בלוח הניטור)."""
    return float(((Z[:, 2:] ** 2).sum(1) / (Z[:, 1:] ** 2).sum(1)).mean())


def summarize(vals) -> dict:
    v = np.asarray(vals, dtype=float)
    return {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}


def verdict(abs_a_median: float, dist_z2_median: float, v2_abs_a_max: float) -> str:
    if abs_a_median >= RULES["closed_abs_a_min"] and dist_z2_median <= RULES["closed_dist_z2_max"]:
        return "closed"
    return "narrowed" if abs_a_median > v2_abs_a_max else "persists"


def bracket_spread(composer, zs: list[torch.Tensor], tgt: np.ndarray) -> dict:
    """max על זוגות עצי הסוגריים של ‖B_i − B_j‖² / tr Cov(tgt), לכל שרשרת (כמו ב־3b-v2 ובספרינט 4)."""
    d = tr_cov(tgt)
    br = [SE._np(v) for _, v in B.all_bracketings(composer, zs)]
    s = np.zeros(len(tgt))
    for i in range(len(br)):
        for j in range(i + 1, len(br)):
            s = np.maximum(s, sq_err(br[i], br[j], d))
    return quant(s)


# ---------- לכל זרע ----------

@torch.no_grad()
def analyze_seed(model, test, X: np.ndarray, varx: float, c9: np.ndarray, std_true: np.ndarray,
                 tail_truth_p50: float) -> tuple[dict, np.ndarray]:
    n = len(test.xs[0])
    zs = [model.encode(x) for x in test.xs]                       # FP32, כמו באימון ובהערכה
    Z = np.concatenate([SE._np(z) for z in zs])
    free = DL.subinterval_fit(Z, X, varx, constrained=False)
    cons = DL.subinterval_fit(Z, X, varx, constrained=True)
    z2 = SE3.global_z2(Z, c9)
    aligned = SE3.conj_np(Z) if z2["use_conj"] else Z
    sgn = -1.0 if z2["use_conj"] else 1.0                         # Z₂ ↔ f̃(−t) = −f(t)
    d9 = tr_cov(c9)
    std = Z.std(0)
    tail = DL.composition_tail(Z[n:2 * n], Z[:n])
    z12 = SE._np(E.compose(torch.as_tensor(Z[n:2 * n]), torch.as_tensor(Z[:n])))
    spread = {}
    for k in (3, 4):
        spread[str(k)] = bracket_spread(model, zs[:k], SE._np(model.encode(test.xk[k - 1])))
    row = {
        "free": free, "constrained": cons,
        "abs_a": abs(free["a"]), "abs_alpha": abs(free["alpha"]),
        "abs_a_minus_alpha": abs(free["a"] - free["alpha"]),
        "z2": z2,
        "full_interval_z2": DL.fixed_readout(Z, X, varx, sgn, 0.0, sgn, 0.0),
        "dist_P8_direct": quant(sq_err(Z, c9, d9)),
        "dist_P8_z2": quant(sq_err(aligned, c9, d9)),
        "linear": SE3.linear_recoverability(Z, c9),
        "std": std.tolist(), "std_ratio": (std / std_true).tolist(),
        "energy_deg2plus": energy_deg2plus(Z),
        "trcov": float(Z.var(0).sum()),
        "tail": quant(tail / tr_cov(z12)),
        "tail_ratio_p50": float(np.median(tail / tr_cov(z12)) / tail_truth_p50),
        "bracket_spread": spread,
    }
    return row, Z


# ---------- גרף ----------

def plot_seed(Z: np.ndarray, use_conj: bool, c9: np.ndarray, picks: list, outpath: Path, seed: str = "0") -> None:
    """הפונקציות הלטנטיות של זרע אחד אחרי Z₂ הגלובלי שלו, מול האמת P_8, על 5 מפות המבחן."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from numpy.polynomial import chebyshev as C

    Za = SE3.conj_np(Z) if use_conj else Z
    dist = sq_err(Za, c9, tr_cov(c9))
    y = np.linspace(-1, 1, 401)
    fig, axes = plt.subplots(1, len(picks), figsize=(14, 3.3), sharex=True, sharey=True)
    for col, (j, label) in enumerate(picks):
        ax = axes[col]
        SE._style(ax)
        ax.plot(y, C.chebval(y, c9[j]), color=SE.INK2, linestyle="--", linewidth=1.3, label="truth P_8 f(y)")
        ax.plot(y, C.chebval(y, Za[j]), color=SE.SEED_COLORS[0], linewidth=1.8,
                label=f"latent f~(y), seed {seed}")
        ax.text(0.97, 0.04, f"coef. dist {dist[j]:.3f}", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8, color=SE.INK2)
        ax.set_ylim(-1.25, 1.25)
        ax.set_title(label, color=SE.INK, fontsize=9, loc="left")
        ax.set_xlabel("y")
    axes[0].legend(frameon=False, fontsize=7.5, labelcolor=SE.INK2, loc="upper left")
    gauge = "conjugate gauge, plotted as -f~(-y)" if use_conj else "direct gauge"
    fig.suptitle(f"Sprint-4 Chebyshev (c5), seed {seed}: latent functions vs truth P_8 after global Z2 "
                 f"({gauge}); coef. dist = ||z - c||^2 / tr Cov(c)",
                 color=SE.INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------- ייחוס ----------

def v2_reference(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    ld, dash, ident, ch = d["latent_diag"], d["dashboard"], d["identifiability"]["per_seed"], d["chains"]
    std_true = np.asarray(dash["truth"]["std_per_degree"])
    out = {}
    for s in ("0", "1"):
        f, c = ld["per_seed"][s]["free"], ld["per_seed"][s]["constrained"]
        out[s] = {"a": f["a"], "c": f["c"], "alpha": f["alpha"], "beta": f["beta"],
                  "abs_a": abs(f["a"]), "abs_alpha": abs(f["alpha"]), "abs_a_minus_alpha": abs(f["a"] - f["alpha"]),
                  "resid_free_p50": f["resid"]["p50"], "resid_constrained_p50": c["resid"]["p50"],
                  "full_interval_z2_p50": ld["per_seed"][s]["full_interval_z2" if ident[s]["z2"]["use_conj"]
                                                            else "full_interval_direct"]["p50"],
                  "dist_P8_z2_p50": ident[s]["singles_z2"]["p50"], "linear_R2": ident[s]["linear"]["R2"],
                  "std_ratio": (np.asarray(dash[s]["std_per_degree"]) / std_true).tolist(),
                  "energy_deg2plus": dash[s]["energy_deg2plus"], "trcov": ld["per_seed"][s]["trcov"],
                  "tail_ratio_p50": ld["per_seed"][s]["tail_ratio_p50"],
                  "bracket_spread_p50": {k: ch[s][k]["bracket_spread"]["p50"] for k in ("3", "4")}}
    out["truth_p8_bracket_spread_p50"] = {k: ch["p8"][k]["bracket_spread"]["p50"] for k in ("3", "4")}
    out["tail_ratio_3b"] = [d["latent_diag_3b"]["per_seed"][s]["tail_ratio_p50"] for s in ("0", "1")]
    return out


# ---------- ראשי ----------

def run(out: Path = OUT, device: str = "cpu") -> dict:
    set_precision_policy()
    t0 = time.time()
    test = T.make_test(TEST_N, TEST_SEED)
    bank, idx, _ = G.make_chains(TEST_N, k_max=4, eps1=1e-3, seed=TEST_SEED)
    c9 = np.concatenate(test.c9)
    X = np.concatenate([SE._np(x) for x in test.xs])
    varx = float(X.var(0).mean())
    std_true = c9.std(0)
    n = len(test.xs[0])
    tail_truth = DL.composition_tail(c9[n:2 * n], c9[:n]) / tr_cov(test.truth[1])
    truth = {"free": DL.subinterval_fit(c9, X, varx, constrained=False),
             "std": std_true.tolist(), "energy_deg2plus": energy_deg2plus(c9), "trcov": float(c9.var(0).sum()),
             "tail": quant(tail_truth), "linear_R2": SE3.linear_recoverability(c9, c9)["R2"]}
    p8 = SimpleNamespace(compose=E.compose)
    zs_p8 = [torch.as_tensor(c, dtype=torch.float32) for c in test.c9]
    truth["bracket_spread"] = {str(k): bracket_spread(p8, zs_p8[:k], test.truth[k - 1]) for k in (3, 4)}

    manifest = S4.main_manifest(out)["cheb"]
    s4 = json.loads((out / "sprint4.json").read_text(encoding="utf-8"))["runs"]["cheb"]
    per_seed, Zs, models = {}, {}, {}
    for s in sorted(manifest):
        tag = manifest[s]
        model, ck = S4.load_model(out, tag, device)
        model = model.cpu() if device != "cpu" else model
        row, Z = analyze_seed(model, test, X, varx, c9, std_true, float(np.median(tail_truth)))
        row["tag"], row["best_step"] = tag, ck.get("best_step")
        row["bracket_spread_sprint4_test_p50"] = {k: s4[str(s)]["k"][k]["bracket_spread"]["p50"] for k in ("3", "4")}
        per_seed[str(s)], Zs[str(s)], models[str(s)] = row, Z, model
        print(f"seed {s} ({tag}): a={row['free']['a']:+.3f} c={row['free']['c']:+.3f} "
              f"alpha={row['free']['alpha']:+.3f} resid={row['free']['resid']['p50']:.2e} "
              f"distZ2={row['dist_P8_z2']['p50']:.3f} R2={row['linear']['R2']:.5f} "
              f"E={row['energy_deg2plus']:.3f} tail={row['tail_ratio_p50']:.3g} "
              f"spread4={row['bracket_spread']['4']['p50']:.2e}", flush=True)

    seeds = list(per_seed)
    col = lambda fn: [fn(per_seed[s]) for s in seeds]
    summary = {
        "a": summarize(col(lambda r: r["free"]["a"])), "c": summarize(col(lambda r: r["free"]["c"])),
        "alpha": summarize(col(lambda r: r["free"]["alpha"])), "beta": summarize(col(lambda r: r["free"]["beta"])),
        "abs_a": summarize(col(lambda r: r["abs_a"])), "abs_alpha": summarize(col(lambda r: r["abs_alpha"])),
        "abs_a_minus_alpha": summarize(col(lambda r: r["abs_a_minus_alpha"])),
        "resid_free_p50": summarize(col(lambda r: r["free"]["resid"]["p50"])),
        "resid_constrained_p50": summarize(col(lambda r: r["constrained"]["resid"]["p50"])),
        "full_interval_z2_p50": summarize(col(lambda r: r["full_interval_z2"]["p50"])),
        "dist_P8_direct_p50": summarize(col(lambda r: r["dist_P8_direct"]["p50"])),
        "dist_P8_z2_p50": summarize(col(lambda r: r["dist_P8_z2"]["p50"])),
        "use_conj_share": float(np.mean(col(lambda r: r["z2"]["use_conj"]))),
        "linear_R2": summarize(col(lambda r: r["linear"]["R2"])),
        "energy_deg2plus": summarize(col(lambda r: r["energy_deg2plus"])),
        "trcov": summarize(col(lambda r: r["trcov"])),
        "tail_ratio_p50": summarize(col(lambda r: r["tail_ratio_p50"])),
        "std_ratio": [summarize(col(lambda r, k=k: r["std_ratio"][k])) for k in range(len(std_true))],
        "bracket_spread_p50": {k: summarize(col(lambda r, k=k: r["bracket_spread"][k]["p50"])) for k in ("3", "4")},
        "bracket_spread_sprint4_test_p50": {k: summarize(col(lambda r, k=k: r["bracket_spread_sprint4_test_p50"][k]))
                                            for k in ("3", "4")},
        "n_seeds_abs_a_ge_closed": int(sum(v >= RULES["closed_abs_a_min"] for v in col(lambda r: r["abs_a"]))),
    }
    sp4 = col(lambda r: r["bracket_spread"]["4"]["p50"])
    summary["spearman"] = {
        "tail_ratio_vs_spread4": SE._spearman(np.array(col(lambda r: r["tail_ratio_p50"])), np.array(sp4)),
        "abs_a_vs_spread4": SE._spearman(np.array(col(lambda r: r["abs_a"])), np.array(sp4)),
        "abs_a_vs_tail_ratio": SE._spearman(np.array(col(lambda r: r["abs_a"])),
                                            np.array(col(lambda r: r["tail_ratio_p50"]))),
        "energy_vs_spread4": SE._spearman(np.array(col(lambda r: r["energy_deg2plus"])), np.array(sp4)),
    }
    v2 = v2_reference(REF_V2)
    v2_abs_a_max = max(v2[s]["abs_a"] for s in ("0", "1"))
    summary["verdict"] = verdict(summary["abs_a"]["median"], summary["dist_P8_z2_p50"]["median"], v2_abs_a_max)

    picks = DL._pick_maps(bank, idx, c9)
    plot_seed(Zs["0"], per_seed["0"]["z2"]["use_conj"], c9, picks, out / "latent_functions_c5.png")
    res = {"meta": {"commit": git_head(), "precision": precision_report(), "device": device,
                    "torch": torch.__version__, "numpy": np.__version__, "seconds": time.time() - t0,
                    "test": {"n_chains": TEST_N, "seed": TEST_SEED, "n_singles": int(len(c9))},
                    "rules": RULES, "reference": str(REF_V2.relative_to(S4.ROOT)).replace("\\", "/")},
           "truth": truth, "per_seed": per_seed, "summary": summary, "v2": v2,
           "picks": [{"index": j, "label": lab} for j, lab in picks]}
    (out / "retract_posthoc.json").write_text(json.dumps(_jsonable(res), indent=1), encoding="utf-8")
    write_md(res, out / "retract_posthoc.md")
    print(f"verdict: {summary['verdict']}  ({time.time() - t0:.0f}s)", flush=True)
    return res


# ---------- דוח ----------

def _f(x: float, nd: int = 3) -> str:
    """נקודה קבועה כשיש לפחות ספרה משמעותית אחת אחרי הנקודה, אחרת כתיב מדעי."""
    return f"{x:.{nd}f}" if 10.0 ** (1 - nd) <= abs(x) < 1e4 or x == 0 else f"{x:.2e}"


def _mr(s: dict, nd: int = 3) -> str:
    return f"{_f(s['median'], nd)} [{_f(s['min'], nd)}, {_f(s['max'], nd)}]"


def write_md(r: dict, path: Path) -> None:
    S, v2, tr, ps = r["summary"], r["v2"], r["truth"], r["per_seed"]
    w0, w1 = v2["0"], v2["1"]
    both = lambda key, nd=3: f"{_f(w0[key], nd)} / {_f(w1[key], nd)}"
    keep = ""
    if path.exists():
        old = path.read_text(encoding="utf-8")
        if HAND_MARK in old:
            keep = old[old.index(HAND_MARK):]
    L = ["# אבחון retract פוסט־הוק: Chebyshev (c5) מספרינט 4", "",
         f"קריאה בלבד: 10 ה־checkpoints השמורים של `Chebyshev (c5)`, בלי אימון ובלי שינוי היפר־פרמטרים. "
         f"המדידה על {r['meta']['test']['n_singles']:,} המפות הבודדות של `make_test(2000, 300)`, "
         "אותו סט שעליו נמדד האבחון של 3b-v2, כך ששתי העמודות מודדות את אותן מפות. "
         f"commit `{r['meta']['commit']}`, ‏torch {r['meta']['torch']}, הקידוד ב־FP32 על {r['meta']['device']}, "
         f"ההתאמות ב־FP64. זמן ריצה {r['meta']['seconds']:.0f} שניות.", "",
         "ההתאמה הגלובלית `f̃(a·t + c) ≈ α·f(t) + β`, ארבעה מספרים לכל זרע. retract מדויק נותן `α = a` ו־`β = c`, "
         "ו־`|a| < 1` אומר שהלטנט מקודד את המפה רק על תת־הקטע `[c−|a|, c+|a|]`. "
         "`|a| = |α| = 1` עם `c = β = 0` הוא האמת עד כדי Z₂.", "",
         "## 1. התוצאה", "",
         f"**ה־retract {VERDICT_HE[S['verdict']]}** (הכללים נקבעו לפני ההרצה: נסגר אם חציון `|a|` ≥ "
         f"{RULES['closed_abs_a_min']} וגם חציון המרחק ל־`P_8` אחרי Z₂ ≤ {RULES['closed_dist_z2_max']}; "
         f"הצטמצם אם חציון `|a|` עולה על {max(w0['abs_a'], w1['abs_a']):.3f}, ה־`|a|` הגדול מבין זרעי 3b-v2). "
         f"{S['n_seeds_abs_a_ge_closed']} מתוך 10 זרעים עם `|a|` ≥ {RULES['closed_abs_a_min']}.", "",
         "| מדד | ספרינט 4 c5: חציון [טווח], 10 זרעים | 3b-v2 זרע 0 / 1 | אמת `P_8` |",
         "|---|---|---|---|",
         f"| `|a|` | {_mr(S['abs_a'])} | {both('abs_a')} | {abs(tr['free']['a']):.3f} |",
         f"| `|α|` | {_mr(S['abs_alpha'])} | {both('abs_alpha')} | {abs(tr['free']['alpha']):.3f} |",
         f"| `|a − α|` | {_mr(S['abs_a_minus_alpha'])} | {both('abs_a_minus_alpha')} | "
         f"{_f(abs(tr['free']['a'] - tr['free']['alpha']))} |",
         f"| `c` | {_mr(S['c'])} | {w0['c']:+.3f} / {w1['c']:+.3f} | {_f(tr['free']['c'])} |",
         f"| `β` | {_mr(S['beta'])} | {w0['beta']:+.3f} / {w1['beta']:+.3f} | {_f(tr['free']['beta'])} |",
         f"| שארית ההתאמה החופשית (חציון על המפות) | {_mr(S['resid_free_p50'])} | {both('resid_free_p50')} | "
         f"{_f(tr['free']['resid']['p50'])} |",
         f"| שארית retract מדויק `α = a`, ‏`β = c` | {_mr(S['resid_constrained_p50'])} | "
         f"{both('resid_constrained_p50')} | – |",
         f"| קריאה ישירה על כל [-1,1] אחרי Z₂ (`a = α = ±1`, ‏`c = β = 0`) | {_mr(S['full_interval_z2_p50'])} | "
         f"{both('full_interval_z2_p50')} | 0 |",
         f"| מרחק ל־`P_8` אחרי Z₂ גלובלי (חציון) | {_mr(S['dist_P8_z2_p50'])} | {both('dist_P8_z2_p50')} | 0 |",
         f"| R² של רגרסיה לינארית חופשית ל־`c_0..c_8` | {_mr(S['linear_R2'], 5)} | "
         f"{_f(w0['linear_R2'], 5)} / {_f(w1['linear_R2'], 5)} | 1 |",
         f"| אנרגיה בדרגות ≥ 2 | {_mr(S['energy_deg2plus'], 4)} | {both('energy_deg2plus', 4)} | "
         f"{tr['energy_deg2plus']:.4f} |",
         f"| `tr Cov(z)` | {_mr(S['trcov'])} | {both('trcov')} | {tr['trcov']:.3f} |",
         f"| זנב הקומפוזיציה מעל דרגה 8, יחס לאמת (חציונים) | {_mr(S['tail_ratio_p50'], 2)} | "
         f"{w0['tail_ratio_p50']:.1f} / {w1['tail_ratio_p50']:.1f} | 1 |",
         f"| פיזור הסוגריים k=3 (חציון), הסט הזה | {_mr(S['bracket_spread_p50']['3'])} | "
         f"{_f(w0['bracket_spread_p50']['3'])} / {_f(w1['bracket_spread_p50']['3'])} | "
         f"{_f(tr['bracket_spread']['3']['p50'])} |",
         f"| פיזור הסוגריים k=4 (חציון), הסט הזה | {_mr(S['bracket_spread_p50']['4'])} | "
         f"{_f(w0['bracket_spread_p50']['4'])} / {_f(w1['bracket_spread_p50']['4'])} | "
         f"{_f(tr['bracket_spread']['4']['p50'])} |",
         f"| פיזור הסוגריים k=4 (חציון), סט המבחן של ספרינט 4 | "
         f"{_mr(S['bracket_spread_sprint4_test_p50']['4'])} | – | – |", "",
         "השאריות בטבלה הן חציון על המפות; ההתאמות עצמן ממזערות את הממוצע, ולכן החציון של ההתאמה החופשית "
         "יכול לצאת גבוה מזה של ההתאמה המוגבלת. "
         f"Z₂ הגלובלי נבחר (צמוד) ב־{S['use_conj_share'] * 10:.0f} מתוך 10 זרעים. "
         f"יחס הזנב ב־3b המקורי היה {v2['tail_ratio_3b'][0]:.0f} / {v2['tail_ratio_3b'][1]:.0f}. "
         f"פיזור הסוגריים של האמת `P_8` מחושב באותו מנוע 37 הנקודות ב־FP32 "
         f"(ב־3b-v2 נרשם {_f(v2['truth_p8_bracket_spread_p50']['3'])} / {_f(v2['truth_p8_bracket_spread_p50']['4'])} "
         "ל־k=3 / k=4).", "",
         "## 2. סטיית התקן לכל דרגה", "",
         "| k | std אמת | ספרינט 4 c5: יחס לאמת, חציון [טווח] | 3b-v2: יחס, זרע 0 / 1 |",
         "|---|---|---|---|"]
    for k, st in enumerate(S["std_ratio"]):
        L.append(f"| {k} | {tr['std'][k]:.4f} | {_mr(st, 2)} | {w0['std_ratio'][k]:.2f} / {w1['std_ratio'][k]:.2f} |")
    L += ["", "## 3. לפי זרע", "",
          "| זרע | checkpoint | `a`, ‏`c` | `α`, ‏`β` | שארית | מרחק Z₂ | R² | אנרגיה | יחס זנב | "
          "פיזור k=3 / k=4 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for s, p in ps.items():
        f = p["free"]
        L.append(f"| {s} | `{p['tag']}` | {f['a']:+.3f}, {f['c']:+.3f} | {f['alpha']:+.3f}, {f['beta']:+.3f} | "
                 f"{_f(f['resid']['p50'])} | {p['dist_P8_z2']['p50']:.3f} | {p['linear']['R2']:.5f} | "
                 f"{p['energy_deg2plus']:.4f} | {_f(p['tail_ratio_p50'], 2)} | "
                 f"{_f(p['bracket_spread']['3']['p50'])} / {_f(p['bracket_spread']['4']['p50'])} |")
    sp = S["spearman"]
    L += ["", "## 4. הקשר לפיזור הסוגריים", "",
          "מתאם Spearman על 10 הזרעים (תיאורי בלבד, n = 10):", "",
          f"- יחס הזנב מול פיזור k=4: {sp['tail_ratio_vs_spread4']:+.2f}",
          f"- `|a|` מול פיזור k=4: {sp['abs_a_vs_spread4']:+.2f}",
          f"- `|a|` מול יחס הזנב: {sp['abs_a_vs_tail_ratio']:+.2f}",
          f"- אנרגיה בדרגות ≥ 2 מול פיזור k=4: {sp['energy_vs_spread4']:+.2f}", "",
          "## 5. הגרף", "",
          "![הפונקציות הלטנטיות של זרע 0 מול P_8](latent_functions_c5.png)", "",
          "המפות בגרף (אותן 5 מפות כמו באבחון של 3b-v2): "
          + "; ".join(f"{p['label']} (אינדקס {p['index']})" for p in r["picks"]) + ".", ""]
    path.write_text("\n".join(L) + ("\n" + keep if keep else ""), encoding="utf-8")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Post-hoc retract diagnosis of the sprint-4 Chebyshev c5 checkpoints")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--device", default="cpu")
    a = p.parse_args(argv)
    run(a.out, a.device)


if __name__ == "__main__":
    main()
