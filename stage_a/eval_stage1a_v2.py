"""שלב 1a-v2: הערכה, שער 1a-v2 על 5 זרעים, גרפים ודוח (מפרט סעיפים 6–8).

הרצה (אחרי `train_stage1a_v2 prepare`, ‏`hpo`, ‏`main`), באינטרפרטר עם CUDA:
    python -m stage_a.eval_stage1a_v2

כותב ל־results/stage_1a_v2/: ‏stage_1a_v2.json, ‏stage_1a_v2_report.md, ‏latent_functions_v2.png, ‏e_out_by_family_v2.png.
המדידה עצמה היא הקוד של `eval_stage1a` (שער 1א׳), עם 5 זרעים, מועמד אחד ו־2d אחיד ≥ 0.95.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from numpy.polynomial import chebyshev as C  # noqa: E402

from stage_a import diag_latent as DL  # noqa: E402
from stage_a import eval_sprint4 as ES4  # noqa: E402
from stage_a import eval_stage1a as EV  # noqa: E402
from stage_a import git_head, precision_report, set_precision_policy  # noqa: E402
from stage_a import models as M  # noqa: E402
from stage_a import retract_posthoc as RP  # noqa: E402
from stage_a import sanity_eval as SE  # noqa: E402
from stage_a import sanity_eval_3b as SE3  # noqa: E402
from stage_a import sprint4 as S4  # noqa: E402
from stage_a import train_stage1a as TR  # noqa: E402
from stage_a import train_stage1a_v2 as TV2  # noqa: E402
from stage_a.oracle_eval import _jsonable, sq_err, tr_cov  # noqa: E402

OUT = TV2.OUT
S4_OUT = TV2.S4_OUT
S1A_OUT = TV2.S1A_OUT
SPEC = "docs/specs/2026-12-08-stage-1a-v2.md"
KS = ES4.KS
SEEDS = tuple(str(s) for s in TV2.SEEDS)
MODELS = ("c5", "latent_mlp", "v2")
CHEB_LIKE = ("c5", "v2")
REF_1A = "m2_1a"                                                  # ל־M2 של 1א׳ יש רק זרעים 0, 1: לגרף בלבד
LABELS = {"c5": "Chebyshev c5 (sprint 4)", "latent_mlp": "Latent-MLP (sprint 4)",
          "v2": "1a-v2: anchors + L_hp + staged H1", "m2_1a": "M2 of stage 1A"}
SHORT = {"c5": "c5", "latent_mlp": "Latent-MLP", "v2": "v2", "m2_1a": "M2 (1A)"}
# הצבע הולך עם הישות: c5, ‏Latent-MLP ו־M2 שומרים על הצבע מ־1א׳. ‏v2 מקבל את המקום 6 (ירוק): מקום 5 (מג'נטה)
# נכשל מול האקווה של Latent-MLP ב־CVD ‏(deutan ΔE 4.4). עם 6, כל הזוגות עוברים (validate_palette --pairs all)
COLORS = {"c5": "#257de0", "latent_mlp": "#00b894", "m2_1a": "#f2a600", "v2": "#008a17"}
MARKERS = {"c5": "o", "latent_mlp": "^", "m2_1a": "D", "v2": "P"}
GATE = {**EV.GATE, "c_ext_min": 0.95}
HAND_MARK = EV.HAND_MARK
THRESH_HE = {
    "1a": "[0.95, 1.05]", "1b": "≤ 0.02", "1c": "≤ 0.015", "1d": "≥ 0.998", "2a": "[0.75, 1.25]",
    "2b": None, "2c": "≤ 0.5", "2d": "≥ 0.95", "2e": "[0.9, 1.1]", "3a": "< c5 של אותו זרע, ו־< 1.09e-2",
    "3b": "≥ 1.25", "3c": "≤ 1.5", "3d": "≥ 0.5", "3e": "≤ 2.0",
}


# ---------- טעינה ----------

def load_all(dev) -> tuple[dict, dict]:
    s4m = json.loads((S4_OUT / "main_manifest.json").read_text(encoding="utf-8"))
    man = json.loads((OUT / "main_manifest.json").read_text(encoding="utf-8"))
    src = {}
    for s in SEEDS:
        src[("c5", s)] = (S4_OUT, s4m["cheb"][s], S4_OUT / "runs" / f"probes/cheb/s{s}" / "probe.pt")
        src[("latent_mlp", s)] = (S4_OUT, s4m["latent_mlp"][s], S4_OUT / "runs" / f"probes/latent_mlp/s{s}" / "probe.pt")
        src[("v2", s)] = (OUT, man["v2"]["tags"][s], OUT / "runs" / man["v2"]["probes"][s] / "probe.pt")
    out = {}
    for (m, s), (root, tag, pf) in src.items():
        model, _ = S4.load_model(root, tag, dev)
        hist = json.loads((root / "runs" / tag / "hist.json").read_text(encoding="utf-8"))
        out.setdefault(m, {})[s] = {"model": model, "probe": EV._probe(pf, dev), "hist": hist, "tag": tag,
                                    "probe_tag": str(pf.parent.relative_to(root / "runs")).replace("\\", "/")}
    m1a = json.loads((S1A_OUT / "main_manifest.json").read_text(encoding="utf-8"))
    out[REF_1A] = {s: {"model": S4.load_model(S1A_OUT, m1a["m2"]["tags"][s], dev)[0], "tag": m1a["m2"]["tags"][s]}
                   for s in ("0", "1")}
    return out, man


# ---------- השער ----------

def evaluate_gate(R: dict, LAT: dict, std_true: np.ndarray) -> dict:
    """אותם 14 תנאים של `eval_stage1a.evaluate_gate`, לכל זרע ומזווג לפי זרע; 2d אחיד ≥ 0.95."""
    g, per_seed = GATE, {}
    ek = lambda rr, k: rr["eval"]["k"][str(k)]["e_out"]["p50"]               # noqa: E731
    for s in SEEDS:
        L_, r, c5r, lm = LAT["v2"][s], R["v2"][s], R["c5"][s], R["latent_mlp"][s]
        c = {}
        c["1a"] = EV._crit(L_["abs_a"], THRESH_HE["1a"], g["abs_a"][0] <= L_["abs_a"] <= g["abs_a"][1])
        c["1b"] = EV._crit(abs(L_["free"]["c"]), THRESH_HE["1b"], abs(L_["free"]["c"]) <= g["abs_c_max"])
        dz = L_["dist_P8_z2"]["p50"]
        c["1c"] = EV._crit(dz, THRESH_HE["1c"], dz <= g["dist_z2_max"])
        r2 = L_["linear"]["R2"]
        c["1d"] = EV._crit(r2, THRESH_HE["1d"], r2 >= g["linear_R2_min"])
        sr = [L_["std_ratio"][k] for k in (2, 3, 4)]
        lo, hi = g["std_ratio_k234"]
        c["2a"] = EV._crit(sr, THRESH_HE["2a"], all(lo <= v <= hi for v in sr))
        sh = [L_["std"][k] for k in (6, 7, 8)]
        lim = [max(g["std_hi_mult"] * std_true[k], g["std_hi_floor"]) for k in (6, 7, 8)]
        c["2b"] = EV._crit(sh, "≤ " + " / ".join(f"{v:.4f}" for v in lim), all(v <= t for v, t in zip(sh, lim)))
        cr = [r["family"]["1"]["C"]["p50"] / c5r["family"]["1"]["C"]["p50"],
              r["family"]["2"]["with_C"]["p50"] / c5r["family"]["2"]["with_C"]["p50"],
              r["family"]["4"]["with_C"]["p50"] / c5r["family"]["4"]["with_C"]["p50"]]
        c["2c"] = EV._crit(cr, THRESH_HE["2c"], all(v <= g["c_eout_ratio_max"] for v in cr))
        ext = r["type"]["1"]["C"]["type_preserved"]
        c["2d"] = EV._crit(ext, THRESH_HE["2d"], ext >= g["c_ext_min"])
        amp = r["type"]["1"]["C"]["amp_ratio_p50"]
        c["2e"] = EV._crit(amp, THRESH_HE["2e"], g["c_amp"][0] <= amp <= g["c_amp"][1])
        e4, c54 = ek(r, 4), ek(c5r, 4)
        c["3a"] = EV._crit(e4, THRESH_HE["3a"], e4 < c54 and e4 < g["eout_k4_abs_max"])
        c["3a"]["c5"] = c54
        lr = [ek(lm, k) / ek(r, k) for k in (4, 6)]
        c["3b"] = EV._crit(lr, THRESH_HE["3b"], all(v >= g["lmlp_ratio_min"] for v in lr))
        c["3c"] = EV._crit(r["train"]["drift"], THRESH_HE["3c"], r["train"]["drift"] <= g["drift_max"])
        rq = min(r["eval"]["k"][str(k)]["routing"]["quotient"] for k in (2, 3, 4))
        c["3d"] = EV._crit(rq, THRESH_HE["3d"], rq >= g["routing_min"])
        pr = r["eval"]["k"]["4"]["probe"]["ratio_to_D"]
        c["3e"] = EV._crit(pr, THRESH_HE["3e"], pr <= g["probe_max"])
        per_seed[s] = c
    out = {"per_seed": per_seed}
    for gid in ("1", "2", "3"):
        ok = {s: all(v["pass"] for k, v in per_seed[s].items() if k.startswith(gid)) for s in SEEDS}
        out[f"gate{gid}"] = all(ok.values())
        out[f"gate{gid}_seeds_passing"] = sum(ok.values())
    out["seed_pass"] = {s: all(v["pass"] for v in per_seed[s].values()) for s in SEEDS}
    out["pass"] = out["gate1"] and out["gate2"] and out["gate3"]
    out["failed_by_seed"] = {s: [k for k, v in per_seed[s].items() if not v["pass"]] for s in SEEDS}
    out["failed"] = sorted({k for s in SEEDS for k in out["failed_by_seed"][s]})
    return out


# ---------- גרפים ----------

def plot_latent_functions(Zs: dict, conj: dict, c9: np.ndarray, picks: list, outpath: Path) -> None:
    """שורה לכל זרע (0, 1): האמת, ‏c5, ‏M2 של 1א׳ ו־v2, אחרי ה־Z₂ הגלובלי של כל מודל."""
    y = np.linspace(-1, 1, 401)
    d9 = tr_cov(c9)
    order = ("c5", REF_1A, "v2")
    fig, axes = plt.subplots(2, len(picks), figsize=(15, 7.0), sharex=True, sharey=True)
    for row, s in enumerate(("0", "1")):
        for col, (j, label) in enumerate(picks):
            ax = axes[row, col]
            SE._style(ax)
            ax.plot(y, C.chebval(y, c9[j]), color=SE.INK2, linestyle="--", linewidth=1.3, label="truth P_8")
            lines = []
            for m in order:
                Za = SE3.conj_np(Zs[m][s]) if conj[m][s] else Zs[m][s]
                ax.plot(y, C.chebval(y, Za[j]), color=COLORS[m], linewidth=1.8, marker=MARKERS[m], markevery=50,
                        markersize=5, label=SHORT[m])
                lines.append(f"{SHORT[m]} {sq_err(Za[j:j + 1], c9[j:j + 1], d9)[0]:.3f}")
            ax.text(0.97, 0.04, "coef. dist\n" + "\n".join(lines), transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=7.5, color=SE.INK2, zorder=5,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5})
            ax.set_ylim(-1.25, 1.25)
            ax.set_title(f"{label}, seed {s}", color=SE.INK, fontsize=9, loc="left")
            if row == 1:
                ax.set_xlabel("y")
    axes[0, 0].legend(frameon=False, fontsize=7.5, labelcolor=SE.INK2, loc="upper left")
    fig.suptitle("Stage 1a-v2, seeds 0 and 1: latent functions vs truth P_8 after each model's global Z2; "
                 "coef. dist = ||z - c||^2 / tr Cov(c)", color=SE.INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_family(R: dict, oracle_fam: dict, outpath: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    titles = {"with_C": "chains with at least one family-C (folding) map", "monotone_only": "monotone-only chains"}
    for ax, grp in zip(axes, ("with_C", "monotone_only")):
        SE._style(ax)
        ax.set_yscale("log")
        ks = np.array(KS)
        k_or = ks[1:]                                   # ב־k = 1 האורקל הוא שגיאת FP32 בלבד (ראו הטבלה)
        ax.plot(k_or, [oracle_fam[str(k)][grp]["p50"] for k in k_or], color=SE.INK2, linestyle="--",
                linewidth=1.3, label="oracle P_8 floor (k >= 2)")
        ends = {}
        for i, m in enumerate(MODELS):
            vals = np.array([[R[m][s]["family"][str(k)][grp]["p50"] for k in KS] for s in SEEDS])
            off = (i - 1) * 0.08
            for row in vals:
                ax.scatter(ks + off, row, s=20, color=COLORS[m], marker=MARKERS[m], edgecolors="white",
                           linewidths=0.8, zorder=3)
            gm = np.exp(np.log(vals).mean(0))
            ax.plot(ks + off, gm, color=COLORS[m], linewidth=1.6, label=LABELS[m], zorder=2)
            ends[m] = gm[-1]
        placed = []                                     # תוויות ישירות בלי התנגשות: רווח של 0.22 עשורים לפחות
        for m in sorted(ends, key=lambda q: ends[q]):
            ly = np.log10(ends[m])
            if placed and ly < placed[-1] + 0.22:
                ly = placed[-1] + 0.22
            placed.append(ly)
            ax.text(ks[-1] + 0.25, 10 ** ly, SHORT[m], fontsize=7.5, color=SE.INK2, va="center")
        ax.set_xticks(KS)
        ax.set_xlabel("chain length k (k = 1: single maps)")
        ax.set_title(titles[grp], color=SE.INK, fontsize=9.5, loc="left")
        ax.set_xlim(0.7, 7.1)
    axes[0].set_ylabel("median e_out (dots: seeds 0-4; line: geometric mean)")
    axes[0].legend(frameon=False, fontsize=7.5, labelcolor=SE.INK2, loc="lower right")
    fig.suptitle("Stage 1a-v2: output error by family group, sprint-4 test set (2,000 chains), 5 paired seeds",
                 color=SE.INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------- דוח ----------

_e, _f, _val = EV._e, EV._f, EV._val


def _mr(vals: list, fmt) -> str:
    """חציון [מינימום, מקסימום]."""
    v = np.asarray(vals, dtype=float)
    return f"{fmt(float(np.median(v)))} [{fmt(float(v.min()))}, {fmt(float(v.max()))}]"


def _summary_rows(R: dict, LAT: dict) -> list[tuple]:
    """מדדי מפתח לכל זרע: (שם, פונקציה (מודל, זרע) → ערך, פורמט, מודלים)."""
    ek = lambda m, s, k: R[m][s]["eval"]["k"][str(k)]["e_out"]["p50"]          # noqa: E731
    fam = lambda m, s, k, g: R[m][s]["family"][str(k)][g]["p50"]               # noqa: E731
    return [
        ("‏`e_out` חציוני, k = 2", lambda m, s: ek(m, s, 2), _e, MODELS),
        ("‏`e_out` חציוני, k = 4", lambda m, s: ek(m, s, 4), _e, MODELS),
        ("‏`e_out` חציוני, k = 6", lambda m, s: ek(m, s, 6), _e, MODELS),
        ("‏`e_out` של בודדות C, k = 1", lambda m, s: fam(m, s, 1, "C"), _e, MODELS),
        ("‏`e_out` עם C, k = 4", lambda m, s: fam(m, s, 4, "with_C"), _e, MODELS),
        ("שימור קיצון ב־C, k = 1", lambda m, s: R[m][s]["type"]["1"]["C"]["type_preserved"], _f, MODELS),
        ("‏`|a|`", lambda m, s: LAT[m][s]["abs_a"], _f, CHEB_LIKE),
        ("מרחק Z₂ מ־`P_8`", lambda m, s: LAT[m][s]["dist_P8_z2"]["p50"], lambda v: f"{v:.4f}", CHEB_LIKE),
        ("‏`std` ÷ אמת, k = 4", lambda m, s: LAT[m][s]["std_ratio"][4], lambda v: f"{v:.2f}", CHEB_LIKE),
        ("‏`std` ÷ אמת, k = 7", lambda m, s: LAT[m][s]["std_ratio"][7], lambda v: f"{v:.2f}", CHEB_LIKE),
        ("‏`std` ÷ אמת, k = 8", lambda m, s: LAT[m][s]["std_ratio"][8], lambda v: f"{v:.2f}", CHEB_LIKE),
        ("‏drift", lambda m, s: R[m][s]["train"]["drift"], lambda v: f"{v:.2f}", MODELS),
        ("‏clipping אחרי warmup", lambda m, s: R[m][s]["train"]["clip_rate_after_warmup"], lambda v: f"{100 * v:.1f}%", MODELS),
    ]


def write_report(rep: dict, path: Path) -> None:
    hand = ""
    if path.exists():
        old = path.read_text(encoding="utf-8")
        if HAND_MARK in old:
            hand = old[old.index(HAND_MARK):]
    R, LAT, gate, meta, prep, hpo = rep["runs"], rep["latent"], rep["gate"], rep["meta"], rep["prepare"], rep["hpo"]
    chosen = hpo["chosen"]
    L_: list[str] = []
    a = L_.append
    a("# שלב 1a-v2: מתכון יציב על 5 זרעים — דוח")
    a("")
    a(f"commit `{meta['commit']}`. ‏{meta['precision'].get('device_name', 'GPU')}, `torch {meta['torch']}`, FP32 IEEE, "
      f"TF32 כבוי, אלגוריתמים דטרמיניסטיים. 5 זרעים (0–4), 30,000 צעדים. "
      f"סט המבחן של ספרינט 4: 2,000 שרשראות, `k ≤ 6`.")
    a("")
    a(f"הרישום מראש: `{SPEC}`. ‏c5 ו־Latent-MLP הם ה־checkpoints הקפואים של ספרינט 4 לאותם זרעים, נמדדים באותו קוד. "
      f"המתכון שנבחר: **`λ_hp = {chosen['lam_hp']:g}`**.")
    a("")
    a("## שער 1a-v2")
    a("")
    a("| שער | זרעים שעוברים | פסיקה |")
    a("|---|---|---|")
    for gid, name in (("1", "שער 1: כיול ו־retract"), ("2", "שער 2: אי־השטחה, `c_6..c_8` ושימור קיצון"),
                      ("3", "שער 3: הכללה ויציבות")):
        a(f"| {name} | {gate[f'gate{gid}_seeds_passing']} / 5 | {EV._ok(gate[f'gate{gid}'])} |")
    a(f"| **סה״כ** | {sum(gate['seed_pass'].values())} / 5 | {'**עובר**' if gate['pass'] else '**נכשל**'} |")
    a("")
    fb = [f"זרע {s}: {', '.join(v)}" for s, v in gate["failed_by_seed"].items() if v]
    a("תנאים שנכשלו: " + ("; ".join(fb) if fb else "אין") + ".")
    a("")
    a("המעבר דורש 5 מתוך 5 זרעים בכל אחד משלושת השערים.")
    a("")
    a("| # | תנאי | סף | " + " | ".join(f"זרע {s}" for s in SEEDS) + " | עוברים |")
    a("|---|---|---|" + "---|" * len(SEEDS) + "---|")
    for cid in EV.CRIT_HE:
        cs = [gate["per_seed"][s][cid] for s in SEEDS]
        thr = cs[0]["threshold"]
        a(f"| {cid} | {EV.CRIT_HE[cid]} | {thr} | " + " | ".join(f"{_val(c['value'])} {'✓' if c['pass'] else '✗'}" for c in cs)
          + f" | {sum(c['pass'] for c in cs)} / 5 |")
    a("")
    a("**3a, הייחוס של c5 לכל זרע:** " + ", ".join(f"זרע {s} {gate['per_seed'][s]['3a']['c5']:.3e}" for s in SEEDS) + ".")
    a("")
    a("## סיכום לפי זרע: חציון וטווח")
    a("")
    a("| מדד | מודל | " + " | ".join(f"זרע {s}" for s in SEEDS) + " | חציון [טווח] |")
    a("|---|---|" + "---|" * len(SEEDS) + "---|")
    for name, fn, fmt, models in _summary_rows(R, LAT):
        for m in models:
            vals = [fn(m, s) for s in SEEDS]
            a(f"| {name} | {SHORT[m]} | " + " | ".join(fmt(v) for v in vals) + f" | {_mr(vals, fmt)} |")
    a("")
    a("## 0. בדיקות והכנה")
    a("")
    a(f"`pytest stage_a/tests`: **{rep['pytest']}**.")
    a("")
    a(f"- **‏`eps_slope = {prep['eps']['eps']:g}`**, מהכיול של 1א׳ על האמת.")
    a(f"- **מונה הצעדים:** " + ", ".join(f"`{r['tag']}` {r['steps_counted']}" for r in rep["schedule_check"])
      + ". ההצלבה מול ה־`w` של הלולאה רצה בכל צעד, ושום ריצה לא נעצרה.")
    late = [r for r in rep["schedule_check"] if r["best_step"] is not None and r["best_step"] <= 3000]
    a("- **checkpoint לפני סוף ה־ramp של H1 (צעד ≤ 3,000):** "
      + (", ".join(f"`{r['tag']}` בצעד {r['best_step']} (γ = {r['gamma_at_best']:.3f})" for r in late) if late else "אין")
      + ".")
    a("")
    a("**הסקאלה של `L_hp`** (ממוצע `Σ_{k=6..8} k²·z_k²`). האימון מעניש את השלישייה. הבודדות וההרכבות מוצגות בנפרד:")
    a("")
    a("| מקור | שלישייה | בודדות (x1, x2) | הרכבות (x12) |")
    a("|---|---|---|---|")
    tv = prep["L_hp_truth_val_lsq"]
    a(f"| אמת, ולידציה (LSQ מדרגה 8) | {tv['triplet']:.2e} | {tv['singles']:.2e} | {tv['x12']:.2e} |")
    a(f"| אמת, בודדות סט המבחן (`P_8` מדויק) | – | {prep['L_hp_truth_test_singles']:.2e} | – |")
    for s, v in prep["L_hp_val_c5"].items():
        a(f"| c5 זרע {s} | {v['triplet']:.2e} | {v['singles']:.2e} | {v['x12']:.2e} |")
    for k, v in prep["L_hp_val_stage_1a"].items():
        a(f"| 1א׳ {k.replace('m1', 'M1').replace('m2', 'M2').replace('/s', ' זרע ')} | {v['triplet']:.2e} | {v['singles']:.2e} | {v['x12']:.2e} |")
    for s in SEEDS:
        v = R["v2"][s]["val_hp"]
        a(f"| **v2 זרע {s}** | {v['triplet']:.2e} | {v['singles']:.2e} | {v['x12']:.2e} |")
    a("")
    a("## 1. ‏Mini-HPO (זרעים 0, 1; ולידציה של `k = 2` בלבד)")
    a("")
    ad = hpo["admissibility"]
    a(f"כשירות, בכל אחד משני הזרעים: `L_id ≤ {ad['L_id_max']:g}`, ‏drift ≤ {ad['drift_max']}, ‏clipping אחרי warmup "
      f"≤ {100 * ad['clip_max']:.0f}%, אנרגיה בדרגות ≥ 2 ≥ {ad['energy_min']}, שימור סוג ב־C ≥ {ad['c_type_min']}.")
    a("")
    a("| `λ_hp` | זרע | select | אנרגיה | שימור סוג ב־C | drift | clipping | `L_id` | `L_hp` (שלישייה) | צעד checkpoint | כשיר |")
    a("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in hpo["configs"]:
        for s, r in c["seeds"].items():
            bad = [k for k, v in r["checks"].items() if not v]
            a(f"| {c['lam_hp']:g} | {s} | {r['select']:.4e} | {r['energy_val']:.3f} | {r['c_type']:.3f} | {r['drift']:.2f} | "
              f"{100 * r['clip']:.1f}% | {r['L_id']:.2e} | {r['val_hp']['triplet']:.2e} | {r['best_step']} | "
              f"{'כן' if r['admissible'] else 'לא (' + ', '.join(bad) + ')'} |")
    a("")
    a("| `λ_hp` | select ממוצע | כשירה בשני הזרעים | נבחרה |")
    a("|---|---|---|---|")
    for c in hpo["configs"]:
        a(f"| {c['lam_hp']:g} | {c['select_mean']:.4e} | {'כן' if c['admissible'] else 'לא'} | "
          f"{'**כן**' if c['ci'] == chosen['ci'] else ''} |")
    a("")
    if not hpo["any_admissible"]:
        a("**אין קונפיגורציה כשירה.** לפי המפרט נבחר ה־select הממוצע הנמוך מכולן, ואימות 5 הזרעים רץ בכל זאת.")
        a("")
    a("## 2. כיול ו־retract (סט הבודדות של הפוסט־הוק, 8,000 מפות)")
    a("")
    a("| מודל | זרע | `a` | `c` | `α` | שארית חופשית (חציון) | מרחק Z₂ מ־`P_8` | R² ליניארי | אנרגיה ≥ 2 | זנב ÷ אמת | Z₂ צמוד |")
    a("|---|---|---|---|---|---|---|---|---|---|---|")
    for m in CHEB_LIKE:
        for s in SEEDS:
            x = LAT[m][s]
            a(f"| {SHORT[m]} | {s} | {x['free']['a']:+.3f} | {x['free']['c']:+.4f} | {x['free']['alpha']:+.3f} | "
              f"{_e(x['free']['resid']['p50'])} | {x['dist_P8_z2']['p50']:.4f} | {x['linear']['R2']:.5f} | "
              f"{x['energy_deg2plus']:.3f} | {x['tail_ratio_p50']:.3g} | {'כן' if x['z2']['use_conj'] else 'לא'} |")
    tr = rep["truth"]
    a(f"| אמת `P_8` | – | +1.000 | +0.0000 | +1.000 | {_e(tr['free']['resid']['p50'])} | 0 | 1 | {tr['energy_deg2plus']:.3f} | 1 | – |")
    a("")
    a("**‏`std(c_k)` ÷ האמת:**")
    a("")
    a("| מודל | זרע | " + " | ".join(f"k={k}" for k in range(M.N + 1)) + " |")
    a("|---|---|" + "---|" * (M.N + 1))
    for m in CHEB_LIKE:
        for s in SEEDS:
            a(f"| {SHORT[m]} | {s} | " + " | ".join(f"{v:.2f}" for v in LAT[m][s]["std_ratio"]) + " |")
    a("| `std_true` | – | " + " | ".join(f"{v:.4f}" for v in tr["std"]) + " |")
    a("")
    a("![latent](latent_functions_v2.png)")
    a("")
    a("## 3. משפחה C ושימור סוג")
    a("")
    a("`e_out` חציוני לפי קבוצה (נרמול ב־`Var_k` של כל השרשראות):")
    a("")
    a("| מודל | זרע | k=1: C | k=1: A / B / D | k=2: עם C | k=2: C∘C | k=4: עם C | k=4: מונוטוניות | k=6: עם C | k=6: מונוטוניות |")
    a("|---|---|---|---|---|---|---|---|---|---|")
    rows = [(m, s, R[m][s]["family"]) for m in MODELS for s in SEEDS] + [("oracle", "–", rep["oracle_family"])]
    for m, s, f in rows:
        name = "אורקל `P_8`" if m == "oracle" else SHORT[m]
        a(f"| {name} | {s} | {_e(f['1']['C']['p50'])} | {_e(f['1']['A']['p50'])} / {_e(f['1']['B']['p50'])} / {_e(f['1']['D']['p50'])} | "
          f"{_e(f['2']['with_C']['p50'])} | {_e(f['2']['CoC']['p50'])} | {_e(f['4']['with_C']['p50'])} | "
          f"{_e(f['4']['monotone_only']['p50'])} | {_e(f['6']['with_C']['p50'])} | {_e(f['6']['monotone_only']['p50'])} |")
    a("")
    a("**שימור סוג** (שיעור המפות עם אותו מספר קיצון; ‏`eps_slope` מהכיול):")
    a("")
    a("| מודל | זרע | k=1: C | k=1: חציון אמפליטודה ב־C | k=1: A / B / D מונוטוניות | k=2: עם C | k=2: מונוטוניות | k=4: עם C | k=4: מונוטוניות |")
    a("|---|---|---|---|---|---|---|---|---|")
    for m, s, t in [(m, s, R[m][s]["type"]) for m in MODELS for s in SEEDS] + [("oracle", "–", rep["oracle_type"])]:
        name = "אורקל `P_8`" if m == "oracle" else SHORT[m]
        a(f"| {name} | {s} | {_f(t['1']['C']['type_preserved'])} | {_f(t['1']['C']['amp_ratio_p50'])} | "
          f"{_f(t['1']['A']['type_preserved'])} / {_f(t['1']['B']['type_preserved'])} / {_f(t['1']['D']['type_preserved'])} | "
          f"{_f(t['2']['with_C']['type_preserved'])} | {_f(t['2']['monotone_only']['type_preserved'])} | "
          f"{_f(t['4']['with_C']['type_preserved'])} | {_f(t['4']['monotone_only']['type_preserved'])} |")
    a("")
    a("![family](e_out_by_family_v2.png)")
    a("")
    a("## 4. הכללה ויציבות")
    a("")
    a("`e_out` חציוני בסט כולו:")
    a("")
    a("| מודל | זרע | " + " | ".join(f"k={k}" for k in KS) + " |")
    a("|---|---|" + "---|" * len(KS))
    for m in MODELS:
        for s in SEEDS:
            a(f"| {SHORT[m]} | {s} | " + " | ".join(_e(R[m][s]["eval"]["k"][str(k)]["e_out"]["p50"]) for k in KS) + " |")
    a("| אורקל `P_8` | – | " + " | ".join(_e(rep["oracle"][str(k)]["p50"]) for k in KS) + " |")
    a("")
    a("| מודל | זרע | drift | צעד checkpoint | clipping אחרי warmup | מנת ניתוב k=2 / 3 / 4 | probe ÷ D, ‏k=2 / 4 / 6 | פיזור סוגריים k=4 (חציון) |")
    a("|---|---|---|---|---|---|---|---|")
    for m in MODELS:
        for s in SEEDS:
            r = R[m][s]
            kk = r["eval"]["k"]
            rq = " / ".join(f"{kk[str(k)]['routing']['quotient']:.3f}" for k in (2, 3, 4))
            pr = " / ".join(f"{kk[str(k)]['probe']['ratio_to_D']:.3f}" if "probe" in kk[str(k)] else "–" for k in (2, 4, 6))
            a(f"| {SHORT[m]} | {s} | {r['train']['drift']:.2f} | {r['train']['best_step']} | "
              f"{100 * r['train']['clip_rate_after_warmup']:.1f}% | {rq} | {pr} | {_e(kk['4']['bracket_spread']['p50'])} |")
    a("")
    a("ל־c5 ול־Latent-MLP יש probes רק לזרעים 0 ו־1 (ספרינט 4). תנאי 3e בודק את ה־probe של המועמד בלבד.")
    a("")
    a("## 5. העוגנים")
    a("")
    a("| זרע | `L_id` | הקוד של `s0` (c_0..c_3) | הקוד של `s1` (c_0..c_3) |")
    a("|---|---|---|---|")
    for s in SEEDS:
        an = R["v2"][s]["anchor"]
        a(f"| {s} | {an['L_id']:.2e} | " + ", ".join(f"{v:+.4f}" for v in an["codes"][0][:4]) + " | "
          + ", ".join(f"{v:+.4f}" for v in an["codes"][1][:4]) + " |")
    a("| יעד | 0 | +0.0000, +0.8500, +0.0000, +0.0000 | +0.0000, +0.6625, +0.0000, -0.0625 |")
    a("")
    a("## 6. סטיות מהמפרט")
    a("")
    for d in rep["deviations"] or ["אין."]:
        a(f"- {d}")
    a("")
    a(HAND_MARK if not hand else hand.rstrip("\n"))
    a("")
    path.write_text("\n".join(L_) + "\n", encoding="utf-8")


# ---------- ראשי ----------

def run(dev_name: str = "cuda") -> dict:
    set_precision_policy()
    t0 = time.time()
    dev = torch.device(dev_name)
    prep = TV2.prepare_info()
    eps = prep["eps"]["eps"]
    lab = TR.labels()
    t4 = ES4.make_test4(S4_OUT)
    models, man = load_all(dev)
    R = {}
    for m in MODELS:
        R[m] = {}
        for s in SEEDS:
            e = models[m][s]
            ev = ES4.evaluate_run(e["model"], t4, dev, e["probe"], seed=int(s))
            res = EV.chain_outputs(e["model"], t4, dev)
            fam, typ = EV.family_and_type(res, t4, lab["test"], eps)
            R[m][s] = {"tag": e["tag"], "probe_tag": e["probe_tag"], "eval": ev, "family": fam, "type": typ,
                       "train": EV.summary_row(e["hist"])}
            if m == "v2":
                R[m][s]["anchor"] = e["hist"]["anchor"]
                R[m][s]["val_hp"] = e["hist"]["val_hp"]
            print(f"{m} s{s}: e_out k=4 {ev['k']['4']['e_out']['p50']:.3e}, C k=1 {fam['1']['C']['p50']:.3e}, "
                  f"C type {typ['1']['C']['type_preserved']:.3f}", flush=True)
    orc = EV.oracle_outputs(t4, dev)
    oracle_family, oracle_type = EV.family_and_type(orc, t4, lab["test"], eps)

    ps = EV.posthoc_setup()
    LAT, Zs, conj = {}, {}, {}
    for m in (*CHEB_LIKE, REF_1A):
        LAT[m], Zs[m], conj[m] = {}, {}, {}
        for s in (SEEDS if m != REF_1A else ("0", "1")):
            cpu_model = copy.deepcopy(models[m][s]["model"]).cpu()
            row, Z = RP.analyze_seed(cpu_model, ps["test"], ps["X"], ps["varx"], ps["c9"], ps["std_true"],
                                     ps["tail_truth_p50"])
            LAT[m][s] = row
            if s in ("0", "1"):
                Zs[m][s], conj[m][s] = Z, row["z2"]["use_conj"]
            print(f"{m} s{s}: a={row['free']['a']:+.3f} c={row['free']['c']:+.4f} distZ2={row['dist_P8_z2']['p50']:.4f} "
                  f"R2={row['linear']['R2']:.5f} std2..4={[round(row['std_ratio'][k], 2) for k in (2, 3, 4)]} "
                  f"std6..8={[round(row['std_ratio'][k], 2) for k in (6, 7, 8)]}", flush=True)
    c9 = ps["c9"]
    truth = {"free": DL.subinterval_fit(c9, ps["X"], ps["varx"], constrained=False), "std": ps["std_true"].tolist(),
             "energy_deg2plus": RP.energy_deg2plus(c9)}
    gate = evaluate_gate(R, LAT, ps["std_true"])
    picks = DL._pick_maps(ps["bank"], ps["idx"], c9)
    plot_latent_functions(Zs, conj, c9, picks, OUT / "latent_functions_v2.png")
    plot_family(R, oracle_family, OUT / "e_out_by_family_v2.png")
    hpo = json.loads((OUT / "hpo_selection.json").read_text(encoding="utf-8"))
    sched = [{"tag": models["v2"][s]["tag"], "steps_counted": models["v2"][s]["hist"]["steps_counted"],
              "best_step": models["v2"][s]["hist"]["best_step"], "gamma_at_best": models["v2"][s]["hist"]["gamma_at_best"]}
             for s in SEEDS]
    rep = {"meta": {"commit": git_head(), "precision": precision_report(), "torch": torch.__version__,
                    "numpy": np.__version__, "seconds": None, "spec": SPEC, "gate_thresholds": GATE},
           "pytest": ES4.run_pytest(), "prepare": prep, "hpo": hpo, "manifest": man, "schedule_check": sched,
           "runs": R, "latent": {m: LAT[m] for m in CHEB_LIKE}, "latent_ref_1a": LAT[REF_1A], "truth": truth,
           "oracle": ES4.oracle_rows(t4, dev), "oracle_family": oracle_family, "oracle_type": oracle_type,
           "gate": gate, "picks": [{"index": j, "label": lab_} for j, lab_ in picks], "deviations": []}
    rep["meta"]["seconds"] = time.time() - t0
    (OUT / "stage_1a_v2.json").write_text(json.dumps(_jsonable(rep), indent=1), encoding="utf-8")
    write_report(rep, OUT / "stage_1a_v2_report.md")
    print(f"GATE 1a-v2: {'PASS' if gate['pass'] else 'FAIL'}; seeds passing gate1/2/3: "
          f"{gate['gate1_seeds_passing']}/{gate['gate2_seeds_passing']}/{gate['gate3_seeds_passing']}; "
          f"failed by seed: {gate['failed_by_seed']}", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    return rep


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    run(ap.parse_args(argv).device)


if __name__ == "__main__":
    main()
