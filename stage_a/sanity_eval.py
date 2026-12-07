"""הערכה, לוח ניטור קריסה, גרפים ודוח לספרינט 3a.

מדדים לכל k, כש־Ĉ_k = rollout(E(x_1..x_k)):
- e_lat(k) = ‖Ĉ_k − E(x_{1:k})‖² / tr Cov(E(x_{1:k}))   מול הקידוד של השרשרת עצמה
- e_true(k) = ‖Ĉ_k − P_8 F_k‖² / tr Cov(P_8 F_k)        מול מקדמי האמת (כמו t(k) בשער 1)
- e_out(k) = mean_j (D(Ĉ_k) − x_{1:k})² / Var(x_{1:k})   שגיאת פלט על 64 הנקודות
- R²_eq(k) = 1 − mean e_lat(k)
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from numpy.polynomial import chebyshev as C

from stage_a import cheb_engine as E
from stage_a import data_gen as G
from stage_a import models as M
from stage_a.oracle_eval import _git, _jsonable, quant, sq_err, tr_cov

V64 = C.chebvander(G.UNIFORM64, M.N)
GATE1_JSON = Path("results/gate1/gate1.json")
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEED_COLORS = ["#257de0", "#f47230"]


def _np(t) -> np.ndarray:
    return t.detach().double().numpy() if isinstance(t, torch.Tensor) else np.asarray(t, float)


def _eout(z: np.ndarray, x: np.ndarray, varx: float) -> np.ndarray:
    return ((z @ V64.T - x) ** 2).mean(1) / varx


@torch.no_grad()
def chain_metrics(zs: list, zk: list, test) -> dict:
    """zs: קודים של המפות הבודדות לפי מיקום; zk: קודים של השרשראות. טנזורים float32."""
    out = {}
    for k in range(1, 5):
        pred = _np(E.rollout(zs[:k]))
        tgt_lat, tgt_true = _np(zk[k - 1]), test.truth[k - 1]
        x = _np(test.xk[k - 1])
        varx = float(x.var(0).mean())
        d_lat, d_true = tr_cov(tgt_lat), tr_cov(tgt_true)
        e_lat = sq_err(pred, tgt_lat, d_lat)
        m = {"e_lat": quant(e_lat), "e_true": quant(sq_err(pred, tgt_true, d_true)),
             "e_out": quant(_eout(pred, x, varx)), "reencode": quant(_eout(tgt_lat, x, varx)),
             "R2_eq": 1.0 - float(e_lat.mean())}
        base = {"mean": (np.broadcast_to(tgt_lat.mean(0), tgt_lat.shape),
                         np.broadcast_to(tgt_true.mean(0), tgt_true.shape)),
                "copy_first": (_np(zs[0]), _np(zs[0])), "copy_last": (_np(zs[k - 1]), _np(zs[k - 1]))}
        m["baselines"] = {name: {"e_lat": quant(sq_err(bl, tgt_lat, d_lat)),
                                 "e_true": quant(sq_err(bt, tgt_true, d_true)),
                                 "e_out": quant(_eout(bl, x, varx))}
                          for name, (bl, bt) in base.items()}
        if k >= 3:
            br = [(n, _np(v)) for n, v in E.all_bracketings(zs[:k])]
            m["bracketings"] = {n: quant(sq_err(v, tgt_lat, d_lat)) for n, v in br}
            spread = np.zeros(len(pred))
            for i in range(len(br)):
                for j in range(i + 1, len(br)):
                    spread = np.maximum(spread, sq_err(br[i][1], br[j][1], d_lat))
            m["bracket_spread"] = quant(spread)
        out[k] = m
    return out


def _rankme(Z: np.ndarray) -> float:
    s = np.linalg.svd(Z - Z.mean(0), compute_uv=False)
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


@torch.no_grad()
def dashboard(zs: list, test) -> dict:
    """לוח ניטור קריסה על הקודים של המפות הבודדות במבחן (4 מיקומים)."""
    Z = np.concatenate([_np(z) for z in zs])
    e1 = np.zeros(M.N + 1)
    e1[1] = 1.0
    comm = _np(E.compose(zs[1], zs[0]) - E.compose(zs[0], zs[1]))
    comm_true = test.truth[1] - test.truth_rev12
    cm, ct = np.linalg.norm(comm, axis=1), np.linalg.norm(comm_true, axis=1)
    return {"std_per_degree": Z.std(0).tolist(), "rankme": _rankme(Z),
            "energy_deg2plus": float(((Z[:, 2:] ** 2).sum(1) / (Z[:, 1:] ** 2).sum(1)).mean()),
            "dist_to_constant_p50": float(np.median(np.linalg.norm(Z[:, 1:], axis=1))),
            "dist_to_e1_p50": float(np.median(np.linalg.norm(Z - e1, axis=1))),
            "commutator_p50": float(np.median(cm)), "commutator_true_p50": float(np.median(ct)),
            "commutator_ratio": float(np.median(cm) / np.median(ct)),
            "commutator_spearman": _spearman(cm, ct)}


def seed_agreement(codes: dict, lsq: np.ndarray, c9: np.ndarray) -> dict:
    d = tr_cov(lsq)
    out = {"vs_lsq": {s: quant(sq_err(z, lsq, d)) for s, z in codes.items()},
           "vs_truth": {s: quant(sq_err(z, c9, tr_cov(c9))) for s, z in codes.items()}}
    seeds = list(codes)
    if len(seeds) >= 2:
        za, zb = codes[seeds[0]], codes[seeds[1]]
        direct = sq_err(za, zb, d)
        conj = sq_err(za, _np(E.conj_z2(torch.tensor(zb))), d)
        out["direct"] = quant(direct)
        out["z2_min"] = quant(np.minimum(direct, conj))
        out["z2_conj_closer_share"] = float(np.mean(conj < direct))
    return out


# ---------- גרפים ----------

def _style(ax):
    ax.set_facecolor("white")
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def make_plots(runs: dict, cfg, outdir: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []
    panels = (("rec", "L_rec (train)"), ("eq", "L_eq (train)"), ("comp", "L_comp (train)"))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharex=True)
    for ax, (key, title) in zip(axes, panels):
        _style(ax)
        for i, (seed, (_, hist)) in enumerate(runs.items()):
            iv = hist["summary"]["intervals"]
            steps = [r["step"] for r in iv]
            ys = [max(r[key], 1e-12) for r in iv]
            ax.plot(steps, ys, color=SEED_COLORS[i], linewidth=1.5, label=f"seed {seed}")
            if hist["switch_step"]:
                ax.axvline(hist["switch_step"], color=SEED_COLORS[i], linestyle=":", linewidth=1)
        ax.set_yscale("log")
        ax.set_xlabel("step")
        ax.set_title(title, color=INK, fontsize=10, loc="left")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.suptitle("Training losses per 100-step interval (dotted: warmup switch)", color=INK,
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(outdir / "train_curves.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    files.append("train_curves.png")

    panels = (("max_grad_norm", "max grad norm per interval", True),
              ("clip_rate", "clipping rate per interval", False),
              ("p99_max", "max batch p99 of per-pair loss", True))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharex=True)
    for ax, (key, title, logy) in zip(axes, panels):
        _style(ax)
        for i, (seed, (_, hist)) in enumerate(runs.items()):
            iv = hist["summary"]["intervals"]
            ax.plot([r["step"] for r in iv], [r[key] for r in iv], color=SEED_COLORS[i],
                    linewidth=1.5, label=f"seed {seed}")
        if key == "max_grad_norm":
            ax.axhline(cfg.clip, color=INK2, linestyle="--", linewidth=1)
            ax.text(0.01, cfg.clip * 1.15, "clip threshold", color=INK2, fontsize=8,
                    transform=ax.get_yaxis_transform())
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("step")
        ax.set_title(title, color=INK, fontsize=10, loc="left")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(outdir / "grad_stability.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    files.append("grad_stability.png")
    return files


# ---------- דוח ----------

def _e(x) -> str:
    return f"{x:.2e}"


def _pct(x) -> str:
    return f"{100 * x:.1f}%"


def write_report(res: dict, path: Path) -> None:
    meta, cfg = res["meta"], res["config"]
    L = []
    a = L.append
    a("# ספרינט 3a: בדיקת שפיות עם מפענח אנליטי")
    a("")
    a(f"ריצה: commit `{meta['git_commit'][:10]}`{' (עם שינויים שלא נשמרו)' if meta['git_dirty'] else ''}, "
      f"זרעים {', '.join(map(str, meta['seeds']))}, {cfg['steps']:,} צעדים, batch {cfg['batch']}. "
      f"דאטה: {cfg['n_train']:,} זוגות אימון, {cfg['n_val']:,} ולידציה, {cfg['n_test']:,} שרשראות מבחן באורך 4. "
      f"זמן כולל: {meta['seconds']:.0f} שניות על CPU.")
    a("")
    a("החלטות המימוש שלא הופיעו בפרומפט מתועדות ב־`docs/specs/2026-12-07-stage-a-sprint3a-sanity.md`. "
      "הנוסחה של ההטלה נחתכה בהדבקה, ולכן ההרצה משתמשת ב־`r_out = r / (1 + (r/r_max)**p)**(1/p)` "
      f"עם `p = {M.P_CLAMP:g}` ו־`r_max = {M.R_MAX}`.")
    a("")
    a("## 0. סגירת ספרינטים 1–2")
    a("")
    a(f"`pytest stage_a/tests`: **{meta['pytest_summary']}**. זה כולל את 17 מקרי הבדיקה של המנוע "
      "(בהם gradcheck ב־FP64 והביקורת של 36 מול 37 נקודות), 7 בדיקות דאטה ו־6 בדיקות של רכיבי ספרינט 3a.")
    a("")
    a("## 1. מדדי הצלחה")
    a("")
    a("k=2 נמצא בהתפלגות האימון. k=3 ו־k=4 הם zero-shot: הם לא הופיעו באימון או בבחירת checkpoint. "
      "כל המדדים מנורמלים. ערך 1 שווה לחיזוי הממוצע, ו־0 מושלם.")
    a("")
    a("- **e_lat:** ‏`‖Ĉ_k − E(x_{1:k})‖² / tr Cov`, מול הקידוד של השרשרת עצמה.")
    a("- **e_true:** מול מקדמי האמת `P_8 F_k`. זו אותה הגדרה כמו `t(k)` בשער 1.")
    a("- **e_out:** שגיאת הפלט המפוענח על 64 הנקודות.")
    a("- **re-encode:** ‏`D(E(x_{1:k}))` מול `x_{1:k}`. זו הרצפה של המקודד עצמו.")
    a("")
    g1 = res.get("gate1_t")
    rows = [(f"מודל, זרע {s}", res["chains"][str(s)]) for s in meta["seeds"]]
    rows += [("אורקל LSQ (`E_lsq`)", res["chains"]["lsq"]), ("אורקל `P_8` (=`t(k)`)", res["chains"]["p8"])]
    for k in (2, 3, 4):
        a(f"### k={k}{' (בתוך ההתפלגות)' if k == 2 else ' (zero-shot)'}")
        a("")
        a("| מקודד / בסיס | e_lat חציון | e_lat אחוזון 90 | R²_eq | e_true חציון | e_true אחוזון 90 | e_out חציון | e_out אחוזון 90 | re-encode חציון |")
        a("|---|---|---|---|---|---|---|---|---|")
        for name, ch in rows:
            m = ch[str(k)]
            a(f"| {name} | {_e(m['e_lat']['p50'])} | {_e(m['e_lat']['p90'])} | {m['R2_eq']:.4f} | "
              f"{_e(m['e_true']['p50'])} | {_e(m['e_true']['p90'])} | {_e(m['e_out']['p50'])} | "
              f"{_e(m['e_out']['p90'])} | {_e(m['reencode']['p50'])} |")
        bl = res["chains"][str(meta["seeds"][0])][str(k)]["baselines"]
        for bname, label in (("mean", "חיזוי הממוצע"), ("copy_first", "העתקת `E(x1)`"),
                             ("copy_last", f"העתקת `E(x{k})`")):
            m = bl[bname]
            a(f"| {label} (זרע {meta['seeds'][0]}) | {_e(m['e_lat']['p50'])} | {_e(m['e_lat']['p90'])} | – | "
              f"{_e(m['e_true']['p50'])} | {_e(m['e_true']['p90'])} | {_e(m['e_out']['p50'])} | "
              f"{_e(m['e_out']['p90'])} | – |")
        if g1:
            a(f"| `t({k})` משער 1 (10,000 שרשראות) | – | – | – | {_e(g1[str(k)]['p50'])} | "
              f"{_e(g1[str(k)]['p90'])} | – | – | – |")
        a("")
        if k >= 3:
            a("פיזור בין סדרי הסוגריים (מנורמל כמו e_lat):")
            a("")
            a("| מקודד | חציון | אחוזון 90 | אחוזון 99 | הסוגריים הטובים ביותר (חציון e_lat) |")
            a("|---|---|---|---|---|")
            for name, ch in rows:
                m = ch[str(k)]
                best = min(m["bracketings"].items(), key=lambda kv: kv[1]["p50"])
                s = m["bracket_spread"]
                a(f"| {name} | {_e(s['p50'])} | {_e(s['p90'])} | {_e(s['p99'])} | `{best[0]}` ({_e(best[1]['p50'])}) |")
            a("")
    a("## 2. לוח ניטור קריסה")
    a("")
    a("הלוח מחושב על הקודים של 8,000 המפות הבודדות בסט המבחן (4 מיקומים × 2,000).")
    a("")
    dash = res["dashboard"]
    cols = [str(s) for s in meta["seeds"]] + ["lsq", "truth"]
    names = {**{str(s): f"זרע {s}" for s in meta["seeds"]}, "lsq": "אורקל LSQ", "truth": "אמת `P_8`"}
    a("| מדד | " + " | ".join(names[c] for c in cols) + " |")
    a("|---|" + "---|" * len(cols))
    a("| RankMe (מתוך 9) | " + " | ".join(f"{dash[c]['rankme']:.3f}" for c in cols) + " |")
    a("| אנרגיה בדרגות ≥ 2 (ממוצע) | " + " | ".join(f"{dash[c]['energy_deg2plus']:.4f}" for c in cols) + " |")
    a("| מרחק לקבוע `‖c_{1..8}‖` (חציון) | " + " | ".join(f"{dash[c]['dist_to_constant_p50']:.4f}" for c in cols) + " |")
    a("| מרחק ל־`e_1` (חציון) | " + " | ".join(f"{dash[c]['dist_to_e1_p50']:.4f}" for c in cols) + " |")
    a("| קומוטטור `‖C(z2,z1) − C(z1,z2)‖` (חציון) | " + " | ".join(f"{dash[c]['commutator_p50']:.4f}" for c in cols) + " |")
    a("| יחס לקומוטטור האמיתי (חציונים) | " + " | ".join(f"{dash[c]['commutator_ratio']:.3f}" for c in cols) + " |")
    a("| מתאם Spearman לקומוטטור האמיתי | " + " | ".join(f"{dash[c]['commutator_spearman']:.4f}" for c in cols) + " |")
    a("")
    a("סטיית תקן לכל דרגה, על פני המפות:")
    a("")
    a("| דרגה | " + " | ".join(names[c] for c in cols) + " |")
    a("|---|" + "---|" * len(cols))
    for d in range(M.N + 1):
        a(f"| {d} | " + " | ".join(f"{dash[c]['std_per_degree'][d]:.4f}" for c in cols) + " |")
    a("")
    ag = res["agreement"]
    a("**התאמה בין הזרעים** (מרחק בריבוע מנורמל ב־`tr Cov` של קודי ה־LSQ):")
    a("")
    if "direct" in ag:
        a(f"- זרע מול זרע, ישירות: חציון {_e(ag['direct']['p50'])}, אחוזון 90 {_e(ag['direct']['p90'])}, "
          f"אחוזון 99 {_e(ag['direct']['p99'])}.")
        a(f"- אחרי מזעור על פני Z₂: חציון {_e(ag['z2_min']['p50'])}. ההצמדה קרובה יותר רק ב־"
          f"{_pct(ag['z2_conj_closer_share'])} מהמפות. המפענח האנליטי שובר את סימטריית Z₂, "
          "ולכן ההשוואה הישירה היא הרלוונטית.")
    for s in meta["seeds"]:
        a(f"- זרע {s} מול LSQ: חציון {_e(ag['vs_lsq'][str(s)]['p50'])}, אחוזון 99 {_e(ag['vs_lsq'][str(s)]['p99'])}. "
          f"מול האמת `P_8`: חציון {_e(ag['vs_truth'][str(s)]['p50'])}, אחוזון 99 {_e(ag['vs_truth'][str(s)]['p99'])}.")
    a(f"- רפרנס: LSQ מול האמת `P_8`: חציון {_e(ag['vs_truth']['lsq']['p50'])}.")
    a("")
    a("## 3. יציבות אימון")
    a("")
    a("| מדד | " + " | ".join(f"זרע {s}" for s in meta["seeds"]) + " |")
    a("|---|" + "---|" * len(meta["seeds"]))
    st = {s: res["training"][str(s)] for s in meta["seeds"]}

    def row(label, fn):
        a(f"| {label} | " + " | ".join(fn(st[s]) for s in meta["seeds"]) + " |")

    row("צעד מעבר ה־warmup", lambda h: str(h["switch_step"]))
    row("ה־checkpoint שנבחר (צעד)", lambda h: str(h["best_step"]))
    row("שיעור clipping, כל האימון", lambda h: _pct(h["summary"]["clip_rate_all"]))
    row("שיעור clipping, אחרי ה־warmup",
        lambda h: _pct(h["summary"]["clip_rate_after_warmup"]) if h["summary"]["clip_rate_after_warmup"] is not None else "–")
    row("נורמת גרדיאנט: חציון", lambda h: f"{h['summary']['median_grad_norm']:.3f}")
    row("נורמת גרדיאנט: מקסימום (צעד)",
        lambda h: f"{h['summary']['max_grad_norm']:.2f} ({h['summary']['max_grad_norm_step']})")
    row(f"קפיצות (> פי {cfg['spike_factor']:g} מהחציון של 200 הצעדים הקודמים): סך הכול",
        lambda h: str(h["summary"]["n_spikes"]))
    row("…מהן בחלון המעבר (הפעלת L_eq ו־L_comp)",
        lambda h: f"{len(h['summary']['spikes_transition'])} (צעדים {h['summary']['transition_window'][0]}–"
                  f"{h['summary']['transition_window'][1]})" if h["summary"]["transition_window"] else "–")
    row("…מהן מחוץ לחלון המעבר", lambda h: str(len(h["summary"]["spikes_other"])))
    row("אחוזון 99 של הפסד לזוג: מקסימום על כל האימון", lambda h: _e(h["summary"]["p99_max"]))
    row("אחוזון 99 של הפסד לזוג: 100 הצעדים האחרונים", lambda h: _e(h["summary"]["p99_last_interval"]))
    def val_at_best(h):
        target = h["best_step"] or h["val"][-1]["step"]
        v = next(r for r in h["val"] if r["step"] == target)
        return " / ".join(_e(v[k]) for k in ("rec", "eq", "comp"))

    row("ולידציה ב־checkpoint: L_rec / L_eq / L_comp", val_at_best)
    a("")
    for s in meta["seeds"]:
        sp = st[s]["summary"]["spikes_other"]
        if sp:
            a(f"קפיצות מחוץ לחלון המעבר בזרע {s}, בצעדים: {', '.join(map(str, sp[:20]))}"
              f"{' …' if len(sp) > 20 else ''}.")
    a("")
    a("## גרפים")
    a("")
    a("![עקומות ההפסד](train_curves.png)")
    a("")
    a("![יציבות הגרדיאנט](grad_stability.png)")
    a("")
    path.write_text("\n".join(L), encoding="utf-8")


def _pytest_summary() -> str:
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "stage_a/tests", "-q", "-p", "no:cacheprovider"],
                           capture_output=True, text=True, timeout=600)
        lines = [ln for ln in r.stdout.strip().splitlines() if ln.strip()]
        return lines[-1].strip("= ") if lines else "no output"
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"pytest failed to run: {exc}"


@torch.no_grad()
def write_all(out: Path, cfg, runs: dict, test, norms, seconds: float) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    lsq = M.LsqEncoder()
    enc = {str(s): (lambda x, m=m: m.encode(x)) for s, (m, _) in runs.items()}
    enc["lsq"] = lambda x: lsq(x.double()).float()
    chains, dash, codes = {}, {}, {}
    for name, fn in enc.items():
        zs = [fn(x) for x in test.xs]
        chains[name] = chain_metrics(zs, [fn(x) for x in test.xk], test)
        dash[name] = dashboard(zs, test)
        codes[name] = np.concatenate([_np(z) for z in zs])
    zs_p8 = [torch.tensor(c, dtype=torch.float32) for c in test.c9]
    chains["p8"] = chain_metrics(zs_p8, [torch.tensor(t, dtype=torch.float32) for t in test.truth], test)
    dash["truth"] = dashboard(zs_p8, test)
    c9_all = np.concatenate(test.c9)
    agreement = seed_agreement({s: codes[str(s)] for s in runs}, codes["lsq"], c9_all)
    agreement["vs_truth"]["lsq"] = quant(sq_err(codes["lsq"], c9_all, tr_cov(c9_all)))
    gate1_t = None
    if GATE1_JSON.exists():
        g = json.loads(GATE1_JSON.read_text(encoding="utf-8"))
        gate1_t = {k: g["core"]["t"][k] for k in ("2", "3", "4")}
    from dataclasses import asdict
    res = {
        "meta": {"git_commit": _git("rev-parse", "HEAD"),
                 "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
                 "seeds": list(runs), "seconds": seconds, "pytest_summary": _pytest_summary(),
                 "clamp": {"formula": "r_out = r / (1 + (r/r_max)**p)**(1/p)", "p": M.P_CLAMP,
                           "r_max": M.R_MAX, "radius": "max|f| on 257 Chebyshev-Lobatto points"},
                 "norms": {"var_x": norms.var_x, "var_x12": norms.var_x12, "gamma": norms.gamma.tolist()},
                 "versions": {"python": platform.python_version(), "numpy": np.__version__,
                              "torch": torch.__version__}},
        "config": asdict(cfg),
        "chains": chains, "dashboard": dash, "agreement": agreement, "gate1_t": gate1_t,
        "training": {str(s): {k: v for k, v in h.items() if k != "step_log"} for s, (_, h) in runs.items()},
    }
    res["plots"] = make_plots(runs, cfg, out)
    res_json = _jsonable(res)
    (out / "sanity.json").write_text(json.dumps(res_json, ensure_ascii=False, indent=1), encoding="utf-8")
    write_report(res_json, out / "sanity_report.md")
    return res
