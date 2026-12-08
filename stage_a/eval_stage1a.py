"""שלב 1א׳: הערכה, שער 1א׳, גרפים ודוח (מפרט סעיפים 9–11).

הרצה (אחרי `train_stage1a prepare`, ‏`hpo1`, ‏`hpo2`, ‏`main`), באינטרפרטר עם CUDA:
    python -m stage_a.eval_stage1a

כותב ל־results/stage_1a/: ‏stage_1a.json, ‏stage_1a_report.md, ‏latent_functions_stage1a.png, ‏e_out_by_family.png.
‏c5 ו־Latent-MLP נטענים מה־checkpoints הקפואים של ספרינט 4 ונמדדים באותו קוד.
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

from stage_a import baselines as B  # noqa: E402
from stage_a import cheb_engine as E  # noqa: E402
from stage_a import data_gen as G  # noqa: E402
from stage_a import diag_latent as DL  # noqa: E402
from stage_a import eval_sprint4 as ES4  # noqa: E402
from stage_a import git_head, precision_report, set_precision_policy  # noqa: E402
from stage_a import metrics_type as MT  # noqa: E402
from stage_a import models as M  # noqa: E402
from stage_a import retract_posthoc as RP  # noqa: E402
from stage_a import sanity_eval as SE  # noqa: E402
from stage_a import sanity_eval_3b as SE3  # noqa: E402
from stage_a import sprint4 as S4  # noqa: E402
from stage_a import train_sanity as T  # noqa: E402
from stage_a import train_stage1a as TR  # noqa: E402
from stage_a.oracle_eval import _jsonable, sq_err, tr_cov  # noqa: E402

OUT = TR.OUT
S4_OUT = TR.S4_OUT
SPEC = "docs/specs/2026-12-08-stage-1a-spectral-fidelity.md"
KS = ES4.KS
TYPE_KS = (1, 2, 4)
SEEDS = ("0", "1")
MODELS = ("c5", "m1", "latent_mlp", "m2")                 # סדר הצבעים הקטגורי
CANDIDATES = ("m1", "m2")
CHEB_LIKE = ("c5", "m1", "m2")
LABELS = {"c5": "Chebyshev c5 (sprint 4)", "m1": "M1: anchors + L_tail", "latent_mlp": "Latent-MLP (sprint 4)",
          "m2": "M2: M1 + H1 slope"}
SHORT = {"c5": "c5", "m1": "M1", "latent_mlp": "Latent-MLP", "m2": "M2"}
COLORS = {"c5": "#257de0", "m1": "#f47230", "latent_mlp": "#00b894", "m2": "#f2a600"}
MARKERS = {"c5": "o", "m1": "s", "latent_mlp": "^", "m2": "D"}
GATE = {"abs_a": (0.95, 1.05), "abs_c_max": 0.02, "dist_z2_max": 0.015, "linear_R2_min": 0.998,
        "std_ratio_k234": (0.75, 1.25), "std_hi_mult": 2.0, "std_hi_floor": 0.005,
        "c_eout_ratio_max": 0.5, "c_ext_cap": 0.95, "c_ext_plus": 0.10, "c_amp": (0.9, 1.1),
        "eout_k4_abs_max": 1.09e-2, "lmlp_ratio_min": 1.25, "drift_max": 1.5, "routing_min": 0.5,
        "probe_max": 2.0}
HAND_MARK = "<!-- פרשנות ידנית: נשמרת בהרצה חוזרת -->"


# ---------- טעינה ----------

def _probe(path: Path, dev):
    if not path.exists():
        return None
    pk = torch.load(path, map_location=dev, weights_only=True)
    cfg = S4.Config4()
    p = M.LearnedDecoder(width=cfg.probe_width, depth=cfg.probe_depth).to(dev)
    p.load_state_dict(pk["state_dict"])
    p.eval()
    return p


def load_all(dev) -> tuple[dict, dict]:
    man = json.loads((OUT / "main_manifest.json").read_text(encoding="utf-8"))
    src = {}
    for s in SEEDS:
        src[("c5", s)] = (S4_OUT, TR.C5_TAGS[s], S4_OUT / "runs" / TR.C5_PROBES[s] / "probe.pt")
        src[("latent_mlp", s)] = (S4_OUT, TR.LMLP_TAGS[s], S4_OUT / "runs" / TR.LMLP_PROBES[s] / "probe.pt")
        for m in CANDIDATES:
            src[(m, s)] = (OUT, man[m]["tags"][s], OUT / "runs" / f"probes/{m}/s{s}" / "probe.pt")
    out = {}
    for (m, s), (root, tag, pf) in src.items():
        model, _ = S4.load_model(root, tag, dev)
        hist = json.loads((root / "runs" / tag / "hist.json").read_text(encoding="utf-8"))
        out.setdefault(m, {})[s] = {"model": model, "probe": _probe(pf, dev), "hist": hist, "tag": tag,
                                    "probe_tag": str(pf.parent.relative_to(root / "runs")).replace("\\", "/")}
    return out, man


# ---------- הערכה ----------

@torch.no_grad()
def chain_outputs(model, t4: dict, dev) -> dict:
    xs = [torch.tensor(t4["xs"][t], device=dev) for t in range(ES4.K_MAX)]
    xk = [torch.tensor(t4["xk"][t], device=dev) for t in range(ES4.K_MAX)]
    Zs = [model.encode(x) for x in xs]
    res = {}
    for k in KS:
        x = xk[k - 1]
        y_hat = model.decode(B.rollout(model, Zs[:k]))
        e = ((y_hat - x) ** 2).mean(1) / x.var(0, unbiased=False).mean()
        res[k] = {"e_out": e.double().cpu().numpy(), "y_hat": y_hat.double().cpu().numpy()}
    return res


@torch.no_grad()
def oracle_outputs(t4: dict, dev) -> dict:
    """אורקל P_8: מקדמי האמת של הבודדות, rollout במנוע (FP32) וקריאה אנליטית, כמו בספרינט 4."""
    V64 = torch.tensor(C.chebvander(G.UNIFORM64, M.N), dtype=torch.float32, device=dev)
    c = [torch.tensor(t4["c9"][t], dtype=torch.float32, device=dev) for t in range(ES4.K_MAX)]
    res = {}
    for k in KS:
        x = torch.tensor(t4["xk"][k - 1], device=dev)
        y_hat = E.rollout(c[:k]) @ V64.T
        e = ((y_hat - x) ** 2).mean(1) / x.var(0, unbiased=False).mean()
        res[k] = {"e_out": e.double().cpu().numpy(), "y_hat": y_hat.double().cpu().numpy()}
    return res


def groups_for(fams: np.ndarray, k: int) -> dict:
    g = MT.chain_groups(fams, k)
    if k == 1:
        g["with_C"], g["monotone_only"] = fams[0] == "C", fams[0] != "C"
    return g


def family_and_type(res: dict, t4: dict, fams: np.ndarray, eps: float) -> tuple[dict, dict]:
    fam, typ = {}, {}
    for k in KS:
        groups = groups_for(fams, k)
        fam[str(k)] = MT.group_quantiles(res[k]["e_out"], groups)
        if k in TYPE_KS:
            typ[str(k)] = MT.summarize_type(MT.type_stats(t4["xk"][k - 1], res[k]["y_hat"], eps), groups)
    return fam, typ


def posthoc_setup() -> dict:
    """סט הבודדות של הפוסט־הוק (8,000 מפות), בדיוק כמו `retract_posthoc.run`."""
    test = T.make_test(RP.TEST_N, RP.TEST_SEED)
    bank, idx, _ = G.make_chains(RP.TEST_N, k_max=4, eps1=1e-3, seed=RP.TEST_SEED)
    c9 = np.concatenate(test.c9)
    X = np.concatenate([SE._np(x) for x in test.xs])
    n = len(test.xs[0])
    tail_truth = DL.composition_tail(c9[n:2 * n], c9[:n]) / tr_cov(test.truth[1])
    return {"test": test, "bank": bank, "idx": idx, "c9": c9, "X": X, "varx": float(X.var(0).mean()),
            "std_true": c9.std(0), "tail_truth_p50": float(np.median(tail_truth))}


def summary_row(h: dict) -> dict:
    s = h["summary"]
    return {"drift": h["drift"], "best_step": h["best_step"], "seconds": h["seconds"],
            "clip_rate_after_warmup": s["clip_rate_after_warmup"], "n_spikes": s["n_spikes"],
            "val_at_best": h["val_at_best"]}


# ---------- השער ----------

def _crit(value, threshold: str, ok: bool) -> dict:
    return {"value": value, "threshold": threshold, "pass": bool(ok)}


def evaluate_gate(R: dict, LAT: dict, std_true: np.ndarray) -> dict:
    g, out = GATE, {}
    for m in CANDIDATES:
        out[m] = {"per_seed": {}}
        for s in SEEDS:
            L_, r, c5r, lm = LAT[m][s], R[m][s], R["c5"][s], R["latent_mlp"][s]
            ek = lambda rr, k: rr["eval"]["k"][str(k)]["e_out"]["p50"]          # noqa: E731
            c = {}
            c["1a"] = _crit(L_["abs_a"], f"[{g['abs_a'][0]}, {g['abs_a'][1]}]", g["abs_a"][0] <= L_["abs_a"] <= g["abs_a"][1])
            c["1b"] = _crit(abs(L_["free"]["c"]), f"≤ {g['abs_c_max']}", abs(L_["free"]["c"]) <= g["abs_c_max"])
            dz = L_["dist_P8_z2"]["p50"]
            c["1c"] = _crit(dz, f"≤ {g['dist_z2_max']}", dz <= g["dist_z2_max"])
            r2 = L_["linear"]["R2"]
            c["1d"] = _crit(r2, f"≥ {g['linear_R2_min']}", r2 >= g["linear_R2_min"])
            sr = [L_["std_ratio"][k] for k in (2, 3, 4)]
            lo, hi = g["std_ratio_k234"]
            c["2a"] = _crit(sr, f"[{lo}, {hi}]", all(lo <= v <= hi for v in sr))
            sh = [L_["std"][k] for k in (6, 7, 8)]
            lim = [max(g["std_hi_mult"] * std_true[k], g["std_hi_floor"]) for k in (6, 7, 8)]
            c["2b"] = _crit(sh, "≤ " + ", ".join(f"{v:.4f}" for v in lim), all(v <= t for v, t in zip(sh, lim)))
            cr = [r["family"]["1"]["C"]["p50"] / c5r["family"]["1"]["C"]["p50"],
                  r["family"]["2"]["with_C"]["p50"] / c5r["family"]["2"]["with_C"]["p50"],
                  r["family"]["4"]["with_C"]["p50"] / c5r["family"]["4"]["with_C"]["p50"]]
            c["2c"] = _crit(cr, f"≤ {g['c_eout_ratio_max']} × c5", all(v <= g["c_eout_ratio_max"] for v in cr))
            c5_ext = c5r["type"]["1"]["C"]["type_preserved"]
            thr = min(g["c_ext_cap"], c5_ext + g["c_ext_plus"])
            ext = r["type"]["1"]["C"]["type_preserved"]
            c["2d"] = _crit(ext, f"≥ {thr:.3f}", ext >= thr)
            amp = r["type"]["1"]["C"]["amp_ratio_p50"]
            c["2e"] = _crit(amp, f"[{g['c_amp'][0]}, {g['c_amp'][1]}]", g["c_amp"][0] <= amp <= g["c_amp"][1])
            e4, c54 = ek(r, 4), ek(c5r, 4)
            c["3a"] = _crit(e4, f"< {c54:.3e} (c5) ו־< {g['eout_k4_abs_max']}", e4 < c54 and e4 < g["eout_k4_abs_max"])
            lr = [ek(lm, k) / ek(r, k) for k in (4, 6)]
            c["3b"] = _crit(lr, f"≥ {g['lmlp_ratio_min']}", all(v >= g["lmlp_ratio_min"] for v in lr))
            c["3c"] = _crit(r["train"]["drift"], f"≤ {g['drift_max']}", r["train"]["drift"] <= g["drift_max"])
            rq = min(r["eval"]["k"][str(k)]["routing"]["quotient"] for k in (2, 3, 4))
            c["3d"] = _crit(rq, f"≥ {g['routing_min']}", rq >= g["routing_min"])
            pr = r["eval"]["k"]["4"]["probe"]["ratio_to_D"]
            c["3e"] = _crit(pr, f"≤ {g['probe_max']}", pr <= g["probe_max"])
            out[m]["per_seed"][s] = c
        for gate_id in ("1", "2", "3"):
            out[m][f"gate{gate_id}"] = all(v["pass"] for s in SEEDS for k, v in out[m]["per_seed"][s].items()
                                           if k.startswith(gate_id))
        out[m]["pass"] = out[m]["gate1"] and out[m]["gate2"] and out[m]["gate3"]
        out[m]["failed"] = sorted({k for s in SEEDS for k, v in out[m]["per_seed"][s].items() if not v["pass"]})
    return out


# ---------- גרפים ----------

def plot_latent_functions(Zs: dict, use_conj: dict, c9: np.ndarray, picks: list, outpath: Path) -> None:
    y = np.linspace(-1, 1, 401)
    d9 = tr_cov(c9)
    fig, axes = plt.subplots(1, len(picks), figsize=(15, 3.6), sharex=True, sharey=True)
    for col, (j, label) in enumerate(picks):
        ax = axes[col]
        SE._style(ax)
        ax.plot(y, C.chebval(y, c9[j]), color=SE.INK2, linestyle="--", linewidth=1.3, label="truth P_8")
        lines = []
        for m in CHEB_LIKE:
            Za = SE3.conj_np(Zs[m]) if use_conj[m] else Zs[m]
            ax.plot(y, C.chebval(y, Za[j]), color=COLORS[m], linewidth=1.8, marker=MARKERS[m], markevery=50,
                    markersize=5, label=f"{SHORT[m]}, seed 0")
            lines.append(f"{SHORT[m]} {sq_err(Za[j:j + 1], c9[j:j + 1], d9)[0]:.3f}")
        ax.text(0.97, 0.04, "coef. dist\n" + "\n".join(lines), transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7.5, color=SE.INK2)
        ax.set_ylim(-1.25, 1.25)
        ax.set_title(label, color=SE.INK, fontsize=9, loc="left")
        ax.set_xlabel("y")
    axes[0].legend(frameon=False, fontsize=7.5, labelcolor=SE.INK2, loc="upper left")
    fig.suptitle("Stage 1A, seed 0: latent functions vs truth P_8 after each model's global Z2; "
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
            off = (i - 1.5) * 0.06
            for row in vals:
                ax.scatter(ks + off, row, s=22, color=COLORS[m], marker=MARKERS[m], edgecolors="white",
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
            ax.text(ks[-1] + 0.22, 10 ** ly, SHORT[m], fontsize=7.5, color=SE.INK2, va="center")
        ax.set_xticks(KS)
        ax.set_xlabel("chain length k (k = 1: single maps)")
        ax.set_title(titles[grp], color=SE.INK, fontsize=9.5, loc="left")
        ax.set_xlim(0.7, 7.1)
    axes[0].set_ylabel("median e_out (dots: seeds 0, 1; line: geometric mean)")
    axes[0].legend(frameon=False, fontsize=7.5, labelcolor=SE.INK2, loc="lower right")
    fig.suptitle("Stage 1A: output error by family group, sprint-4 test set (2,000 chains)", color=SE.INK,
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(outpath, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------- דוח ----------

def _e(v) -> str:
    return "–" if v is None else f"{v:.2e}"


def _f(v, nd: int = 3) -> str:
    return "–" if v is None else f"{v:.{nd}f}"


def _ok(p: bool) -> str:
    return "עובר" if p else "**נכשל**"


def _val(v) -> str:
    if isinstance(v, list):
        return " / ".join(_g(x) for x in v)
    return _g(v)


def _g(x) -> str:
    return f"{x:.3e}" if abs(x) < 1e-2 or abs(x) >= 1e3 else f"{x:.4f}"


CRIT_HE = {
    "1a": "‏`|a|` (התאמה חופשית)", "1b": "‏`|c|`", "1c": "מרחק Z₂ מ־`P_8` (חציון)", "1d": "‏R² ליניארי",
    "2a": "‏`std(c_k)/std_true`, ‏k = 2 / 3 / 4", "2b": "‏`std(c_k)`, ‏k = 6 / 7 / 8",
    "2c": "‏`e_out` של C ÷ ‏c5: ‏k = 1 / 2 / 4", "2d": "שימור הקיצון ב־C, ‏k = 1", "2e": "יחס האמפליטודה ב־C, ‏k = 1",
    "3a": "‏`e_out` חציוני, ‏k = 4", "3b": "Latent-MLP ÷ המועמד, ‏k = 4 / 6", "3c": "‏drift",
    "3d": "מנת הניתוב, מינימום על k = 2, 3, 4", "3e": "‏probe ÷ D, ‏k = 4",
}


def write_report(rep: dict, path: Path) -> None:
    hand = ""
    if path.exists():
        old = path.read_text(encoding="utf-8")
        if HAND_MARK in old:
            hand = old[old.index(HAND_MARK):]
    R, LAT, gate, meta, prep = rep["runs"], rep["latent"], rep["gate"], rep["meta"], rep["prepare"]
    hpo1, hpo2 = rep["hpo1"], rep["hpo2"]
    L_: list[str] = []
    a = L_.append
    a("# שלב 1א׳: נאמנות ספקטרלית — דוח")
    a("")
    a(f"commit `{meta['commit']}`. ‏{meta['precision'].get('device_name', 'GPU')}, `torch {meta['torch']}`, FP32 IEEE, "
      f"TF32 כבוי, אלגוריתמים דטרמיניסטיים. 2 זרעים (0, 1) לכל מועמד, 30,000 צעדים. "
      f"סט המבחן של ספרינט 4: 2,000 שרשראות, `k ≤ 6`.")
    a("")
    a(f"הרישום מראש: `{SPEC}`. ‏`c5` ו־Latent-MLP הם ה־checkpoints הקפואים של ספרינט 4, נמדדים באותו קוד.")
    a("")
    a("## שער 1א׳")
    a("")
    a("| מועמד | שער 1: כיול ו־retract | שער 2: אי־השטחה ושימור סוג | שער 3: הכללה ויציבות | פסיקה | תנאים שנכשלו |")
    a("|---|---|---|---|---|---|")
    for m in CANDIDATES:
        gm = gate[m]
        a(f"| {LABELS[m]} | {_ok(gm['gate1'])} | {_ok(gm['gate2'])} | {_ok(gm['gate3'])} | "
          f"{'**עובר**' if gm['pass'] else '**נכשל**'} | {', '.join(gm['failed']) or '–'} |")
    a("")
    a("מועמד עובר רק אם כל התנאים עוברים בשני הזרעים. השלב לא בוחר בין M1 ל־M2.")
    a("")
    for m in CANDIDATES:
        a(f"### {LABELS[m]}")
        a("")
        a("| # | תנאי | סף | זרע 0 | זרע 1 |")
        a("|---|---|---|---|---|")
        for cid in CRIT_HE:
            c0, c1 = gate[m]["per_seed"]["0"][cid], gate[m]["per_seed"]["1"][cid]
            a(f"| {cid} | {CRIT_HE[cid]} | {c0['threshold'] if c0['threshold'] == c1['threshold'] else c0['threshold'] + ' / ' + c1['threshold']} | "
              f"{_val(c0['value'])} {'✓' if c0['pass'] else '✗'} | {_val(c1['value'])} {'✓' if c1['pass'] else '✗'} |")
        a("")
    a("## 0. בדיקות והכנה")
    a("")
    a(f"`pytest stage_a/tests`: **{rep['pytest']}**.")
    a("")
    ep, tm = prep["eps"], prep["timing"]
    a(f"- **כיול מדד הסוג על האמת:** `eps_slope = {ep['eps']:g}`. קריאת `P_8` שומרת על הסוג ב־"
      f"{100 * ep['rates'][str(ep['eps'])] if str(ep['eps']) in ep['rates'] else 100 * list(ep['rates'].values())[-1]:.2f}% "
      f"מ־12,000 המפות הבודדות של סט המבחן (סף 99%).")
    fs = prep["folding_share_by_family"]
    a(f"- **מפות מתקפלות לפי משפחה** (קיצון פנימי ≥ 1 בדגימה): A {fs['A']:.3f}, B {fs['B']:.3f}, C {fs['C']:.3f}, D {fs['D']:.3f}.")
    a(f"- **‏`n_nodes`:** צעד אימון של {tm['t37'] * 1e3:.2f} ms עם 37 צמתים ו־{tm['t65'] * 1e3:.2f} ms עם 65 "
      f"({tm['overhead']:+.1%}, סף 15%), ולכן **`n_nodes = {tm['tail_nodes']}`**. על הולידציה עם הקודים של `c5`, "
      f"השגיאה היחסית בין 37 ל־65 היא {tm['c5_val_tail_rel_err_37_vs_65']:.1e}.")
    a("- **תוויות המשפחה:** הבנקים המשוחזרים זהים לדגימות השמורות של ספרינט 4 (הפרש 0).")
    ref = prep["c5_seed0_reference"]
    a(f"- **ייחוס הכשירות (`c5`, זרע 0, ולידציה):** שימור סוג ב־C {ref['val_type']['C']['type_preserved']:.3f}, "
      f"אנרגיה בדרגות ≥ 2 {ref['energy_val']:.3f}.")
    a("")
    a("## 1. ‏HPO (זרע 0, ולידציה של `k = 2` בלבד)")
    a("")
    for name, sel, key in (("M1", hpo1, "lam_tail"), ("M2", hpo2, "gamma_h1")):
        a(f"**{name}** (כשירות: אנרגיה ≥ {sel['admissibility']['energy_min']}, שימור סוג ב־C ≥ "
          f"{sel['admissibility']['c_type_min']:.3f}):")
        a("")
        a("| ריצה | λ_tail | γ_h1 | select | אנרגיה | שימור סוג ב־C | drift | `L_tail` (65) | `L_id` | כשיר | נבחר |")
        a("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in sel["rows"]:
            a(f"| `{r['tag']}` | {r.get('lam_tail', 0):g} | {r.get('gamma_h1', 0):g} | {r['select']:.4e} | "
              f"{r['energy_val']:.3f} | {r['c_type']:.3f} | {r['drift']:.2f} | {r['val_tail_65']:.2e} | {r['L_id']:.2e} | "
              f"{'כן' if r['admissible'] else 'לא'} | {'**כן**' if r['tag'] == sel['chosen']['tag'] else ''} |")
        a("")
        if not sel["any_admissible"]:
            a("**אין קונפיגורציה כשירה.** לפי המפרט נבחר ה־select הנמוך ביותר מכולם.")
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
    a("![latent](latent_functions_stage1a.png)")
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
    n4 = rep["oracle_family"]["4"]["with_C"]["n"]
    a("")
    a(f"רצפת האורקל על השרשראות עם C ב־`k = 4` ({n4} שרשראות): {_e(rep['oracle_family']['4']['with_C']['p50'])}. "
      f"זה הגבול התחתון של יעד ה־`≤ 0.5 × c5` בתנאי 2c.")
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
    a("![family](e_out_by_family.png)")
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
    a("## 5. העוגנים")
    a("")
    a("| מודל | זרע | `L_id` | הקוד של `s0` (c_0..c_3) | הקוד של `s1` (c_0..c_3) |")
    a("|---|---|---|---|---|")
    for m in CANDIDATES:
        for s in SEEDS:
            an = R[m][s]["anchor"]
            a(f"| {SHORT[m]} | {s} | {an['L_id']:.2e} | " + ", ".join(f"{v:+.4f}" for v in an["codes"][0][:4]) + " | "
              + ", ".join(f"{v:+.4f}" for v in an["codes"][1][:4]) + " |")
    a("| יעד | – | 0 | +0.0000, +0.8500, +0.0000, +0.0000 | +0.0000, +0.6625, +0.0000, -0.0625 |")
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
    prep = TR.prepare_info()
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
            res = chain_outputs(e["model"], t4, dev)
            fam, typ = family_and_type(res, t4, lab["test"], eps)
            R[m][s] = {"tag": e["tag"], "probe_tag": e["probe_tag"], "eval": ev, "family": fam, "type": typ,
                       "train": summary_row(e["hist"])}
            if m in CANDIDATES:
                R[m][s]["anchor"] = e["hist"]["anchor"]
            print(f"{m} s{s}: e_out k=4 {ev['k']['4']['e_out']['p50']:.3e}, C k=1 {fam['1']['C']['p50']:.3e}, "
                  f"C type {typ['1']['C']['type_preserved']:.3f}", flush=True)
    orc = oracle_outputs(t4, dev)
    oracle_family, oracle_type = family_and_type(orc, t4, lab["test"], eps)

    ps = posthoc_setup()
    LAT, Zs, conj = {}, {}, {}
    for m in CHEB_LIKE:
        LAT[m] = {}
        for s in SEEDS:
            cpu_model = copy.deepcopy(models[m][s]["model"]).cpu()
            row, Z = RP.analyze_seed(cpu_model, ps["test"], ps["X"], ps["varx"], ps["c9"], ps["std_true"],
                                     ps["tail_truth_p50"])
            LAT[m][s] = row
            if s == "0":
                Zs[m], conj[m] = Z, row["z2"]["use_conj"]
            print(f"{m} s{s}: a={row['free']['a']:+.3f} c={row['free']['c']:+.4f} distZ2={row['dist_P8_z2']['p50']:.4f} "
                  f"R2={row['linear']['R2']:.5f} std2..4={[round(row['std_ratio'][k], 2) for k in (2, 3, 4)]}", flush=True)
    c9 = ps["c9"]
    truth = {"free": DL.subinterval_fit(c9, ps["X"], ps["varx"], constrained=False), "std": ps["std_true"].tolist(),
             "energy_deg2plus": RP.energy_deg2plus(c9)}
    gate = evaluate_gate(R, LAT, ps["std_true"])
    picks = DL._pick_maps(ps["bank"], ps["idx"], c9)
    plot_latent_functions(Zs, conj, c9, picks, OUT / "latent_functions_stage1a.png")
    plot_family(R, oracle_family, OUT / "e_out_by_family.png")
    hpo1 = json.loads((OUT / "hpo1_selection.json").read_text(encoding="utf-8"))
    hpo2 = json.loads((OUT / "hpo2_selection.json").read_text(encoding="utf-8"))
    rep = {"meta": {"commit": git_head(), "precision": precision_report(), "torch": torch.__version__,
                    "numpy": np.__version__, "seconds": None, "spec": SPEC, "gate_thresholds": GATE},
           "pytest": ES4.run_pytest(), "prepare": prep, "hpo1": hpo1, "hpo2": hpo2, "manifest": man,
           "runs": R, "latent": LAT, "truth": truth, "oracle": ES4.oracle_rows(t4, dev),
           "oracle_family": oracle_family, "oracle_type": oracle_type, "gate": gate,
           "picks": [{"index": j, "label": lab_} for j, lab_ in picks], "deviations": []}
    rep["meta"]["seconds"] = time.time() - t0
    (OUT / "stage_1a.json").write_text(json.dumps(_jsonable(rep), indent=1), encoding="utf-8")
    write_report(rep, OUT / "stage_1a_report.md")
    for m in CANDIDATES:
        print(f"GATE {m}: {'PASS' if gate[m]['pass'] else 'FAIL'} (failed: {gate[m]['failed']})", flush=True)
    print(f"done in {time.time() - t0:.0f}s", flush=True)
    return rep


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    run(ap.parse_args(argv).device)


if __name__ == "__main__":
    main()
