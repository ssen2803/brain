"""הערכה, בדיקות זיהוי וניתוב, לוח ניטור קריסה, שער רשום מראש, גרפים ודוח לספרינט 3b.

מדדים לכל k, כש־Ĉ_k = rollout(E(x_1..x_k)) ו־D הוא המפענח של אותו מודל:
- e_lat, R²_eq: כמו ב־3a, בקואורדינטות של המודל עצמו.
- e_out(k) = mean_j (D(Ĉ_k) − x_{1:k})² / Var(x_{1:k}); ‏re-encode: אותו דבר עם D(E(x_{1:k})).
- e_true(k): מול P_8 F_k, ישירות ואחרי Z₂ גלובלית (סימן אחד לזרע, נבחר על המפות הבודדות).
- יחס ניתוב: ‖D(Ĉ_k) − D(E(x_{1:k}))‖ / ‖Ĉ_k − E(x_{1:k})‖, מול הרווח ‖V·δ‖/‖δ‖ של המפענח האנליטי על אותו הפרש.
"""
from __future__ import annotations

import json
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from stage_a import cheb_engine as E
from stage_a import models as M
from stage_a import sanity_eval as SE
from stage_a.oracle_eval import _git, _jsonable, quant, sq_err, tr_cov

V64 = SE.V64
SANITY_3A_JSON = Path("results/sanity_3a/sanity.json")
SPEC = "docs/specs/2026-12-07-stage-a-sprint3b-learned-decoder.md"
N_JAC = 2000
GATE = {"G1a_R2_eq_k2_min": 0.98, "G1b_rankme_rel_tol": 0.10, "G1c_comm_spearman_min": 0.95,
        "G1d_energy_frac_min": 0.5, "G2a_baseline_frac_max": 0.1, "G2b_reencode_mult_max": 5.0,
        "G3a_agree_p50_max": 1e-2, "G3a_agree_p90_max": 5e-2, "G3b_routing_quot_min": 0.5,
        "G3c_probe_mult_max": 2.0}


def quant10(v: np.ndarray) -> dict:
    q = quant(v)
    q["p10"] = float(np.quantile(v, 0.1))
    return q


def _t64(z) -> torch.Tensor:
    return torch.as_tensor(np.asarray(z, dtype=np.float64))


def conj_np(z: np.ndarray) -> np.ndarray:
    return SE._np(E.conj_z2(_t64(z)))


def affine_np(z: np.ndarray, a: float, b: float) -> np.ndarray:
    return SE._np(E.conj_affine(_t64(z), a, b))


def analytic_decode(z) -> torch.Tensor:
    z = torch.as_tensor(z)
    return z @ torch.as_tensor(V64, dtype=z.dtype).T


# ---------- מדדי שרשרת ----------

@torch.no_grad()
def chain_metrics_3b(zs: list, zk: list, test, decode) -> tuple[dict, dict]:
    """zs: קודי המפות הבודדות לפי מיקום; zk: קודי השרשראות. מחזיר מדדים ואת התחזיות Ĉ_k."""
    out, preds = {}, {}
    for k in range(1, 5):
        pred_t, tgt_t = E.rollout(zs[:k]), zk[k - 1]
        pred, tgt = SE._np(pred_t), SE._np(tgt_t)
        x = SE._np(test.xk[k - 1])
        varx = float(x.var(0).mean())
        d_lat = tr_cov(tgt)
        e_lat = sq_err(pred, tgt, d_lat)
        out_pred, out_tgt = SE._np(decode(pred_t)), SE._np(decode(tgt_t))
        m = {"e_lat": quant(e_lat), "R2_eq": 1.0 - float(e_lat.mean()),
             "e_out": quant(((out_pred - x) ** 2).mean(1) / varx),
             "reencode": quant(((out_tgt - x) ** 2).mean(1) / varx)}
        dl = np.linalg.norm(pred - tgt, axis=1)
        ok = dl > 1e-9
        if ok.sum() > 0:
            gain = np.linalg.norm(out_pred - out_tgt, axis=1)[ok] / dl[ok]
            gain_an = np.linalg.norm((pred - tgt) @ V64.T, axis=1)[ok] / dl[ok]
            m["routing"] = {"gain": quant10(gain), "gain_analytic": quant10(gain_an),
                            "quotient": quant10(gain / gain_an), "n": int(ok.sum())}
        base = {"mean": np.broadcast_to(tgt.mean(0), tgt.shape).copy(),
                "copy_first": SE._np(zs[0]), "copy_last": SE._np(zs[k - 1])}
        m["baselines"] = {}
        for name, bl in base.items():
            ob = SE._np(decode(torch.as_tensor(bl, dtype=torch.float32)))
            m["baselines"][name] = {"e_lat": quant(sq_err(bl, tgt, d_lat)),
                                    "e_out": quant(((ob - x) ** 2).mean(1) / varx)}
        if k >= 3:
            br = [(n, SE._np(v)) for n, v in E.all_bracketings(zs[:k])]
            m["bracketings"] = {n: quant(sq_err(v, tgt, d_lat)) for n, v in br}
            spread = np.zeros(len(pred))
            for i in range(len(br)):
                for j in range(i + 1, len(br)):
                    spread = np.maximum(spread, sq_err(br[i][1], br[j][1], d_lat))
            m["bracket_spread"] = quant(spread)
        out[k] = m
        preds[k] = pred
    return out, preds


# ---------- זיהוי ----------

def global_z2(src: np.ndarray, tgt: np.ndarray) -> dict:
    """סימן אחד לכל הדאטה: האם conj_z2(src) קרוב יותר ל־tgt מ־src עצמו (בממוצע)."""
    d = tr_cov(tgt)
    direct, conj = float(sq_err(src, tgt, d).mean()), float(sq_err(conj_np(src), tgt, d).mean())
    return {"use_conj": conj < direct, "mean_direct": direct, "mean_conj": conj}


def fit_affine(src: np.ndarray, tgt: np.ndarray, max_iter: int = 200) -> dict:
    """min על (a, b) של mean ‖tgt − ψ_{a,b}(src)‖² / tr Cov(tgt), עם ψ(f) = φ∘f∘φ⁻¹, ‏φ(x) = ax + b."""
    S, Tg, d = _t64(src), _t64(tgt), tr_cov(tgt)
    best = None
    for a0 in (1.0, -1.0):
        a = torch.tensor(a0, dtype=torch.float64, requires_grad=True)
        b = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([a, b], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-14, tolerance_change=1e-16)

        def closure():
            with torch.enable_grad():
                opt.zero_grad()
                loss = ((E.conj_affine(S, a, b) - Tg) ** 2).sum(1).mean() / d
                loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            loss = float(((E.conj_affine(S, a, b) - Tg) ** 2).sum(1).mean() / d)
        if np.isfinite(loss) and (best is None or loss < best["loss"]):
            best = {"a": float(a.detach()), "b": float(b.detach()), "loss": loss}
    best["resid"] = quant(sq_err(affine_np(src, best["a"], best["b"]), tgt, d))
    return best


def linear_recoverability(z: np.ndarray, c: np.ndarray) -> dict:
    """רגרסיה אפינית חופשית מהלטנט למקדמי האמת (90 פרמטרים)."""
    A = np.hstack([z, np.ones((len(z), 1))])
    coef, *_ = np.linalg.lstsq(A, c, rcond=None)
    fit = A @ coef
    r2 = 1.0 - float(((fit - c) ** 2).sum() / ((c - c.mean(0)) ** 2).sum())
    return {"R2": r2, "resid": quant(sq_err(fit, c, tr_cov(c)))}


def identifiability(singles: dict, preds: dict, test) -> dict:
    c9 = np.concatenate(test.c9)
    d9 = tr_cov(c9)
    out = {"per_seed": {}}
    for s, Z in singles.items():
        ch = global_z2(Z, c9)
        align = conj_np if ch["use_conj"] else (lambda z: z)
        aff = fit_affine(c9, Z)
        e_true = {}
        for k in range(1, 5):
            tgt = test.truth[k - 1]
            d = tr_cov(tgt)
            p = preds[s][k]
            tk = affine_np(tgt, aff["a"], aff["b"])
            e_true[k] = {"direct": quant(sq_err(p, tgt, d)), "z2": quant(sq_err(align(p), tgt, d)),
                         "affine": quant(sq_err(p, tk, tr_cov(tk)))}
        out["per_seed"][s] = {"z2": ch, "e_true": e_true, "affine_fit": aff,
                              "singles_direct": quant(sq_err(Z, c9, d9)),
                              "singles_z2": quant(sq_err(align(Z), c9, d9)),
                              "linear": linear_recoverability(Z, c9)}
    seeds = list(singles)
    if len(seeds) >= 2:
        za, zb = singles[seeds[0]], singles[seeds[1]]
        d = tr_cov(za)
        direct, conj = sq_err(zb, za, d), sq_err(conj_np(zb), za, d)
        use_conj = bool(conj.mean() < direct.mean())
        out["agreement"] = {"pair": seeds[:2], "direct": quant(direct),
                            "z2_global": quant(conj if use_conj else direct), "z2_global_use_conj": use_conj,
                            "z2_per_example": quant(np.minimum(direct, conj)),
                            "per_example_conj_share": float(np.mean(conj < direct)),
                            "affine": fit_affine(zb, za)}
    return out


# ---------- לוח ניטור ----------

def jacobian_norms(z_outer: torch.Tensor, z_inner: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """נורמת ספקטרום של ∂compose(z_outer, z_inner)/∂z_inner ו־∂/∂z_outer, לכל דוגמה (FP64)."""
    zo = z_outer.detach().double().clone().requires_grad_(True)
    zi = z_inner.detach().double().clone().requires_grad_(True)
    with torch.enable_grad():
        out = E.compose(zo, zi)
        n = out.shape[-1]
        Jo = torch.zeros(len(zo), n, n, dtype=torch.float64)
        Ji = torch.zeros_like(Jo)
        for i in range(n):
            go, gi = torch.autograd.grad(out[:, i].sum(), (zo, zi), retain_graph=i < n - 1)
            Jo[:, i], Ji[:, i] = go, gi
    return (torch.linalg.matrix_norm(Ji, ord=2).numpy(), torch.linalg.matrix_norm(Jo, ord=2).numpy())


def dashboard_3b(zs: list, test) -> dict:
    d = SE.dashboard(zs, test)
    ji, jo = jacobian_norms(zs[1][:N_JAC], zs[0][:N_JAC])           # C(z2, z1): z1 פנימי
    d["jac_inner"], d["jac_outer"] = quant(ji), quant(jo)
    return d


# ---------- שער ----------

def evaluate_gate(r: dict) -> dict:
    g, seeds = GATE, [str(s) for s in r["meta"]["seeds"]]
    truth = r["dashboard"]["truth"]
    rows = []

    def per_seed(gid, label, thr, fn):
        vals, oks = {}, {}
        for s in seeds:
            vals[s], oks[s] = fn(s)
        rows.append({"id": gid, "label": label, "threshold": thr, "values": vals, "pass": oks})

    per_seed("G1a", "R²_eq(k=2)", f"≥ {g['G1a_R2_eq_k2_min']}",
             lambda s: (r["chains"][s]["2"]["R2_eq"], r["chains"][s]["2"]["R2_eq"] >= g["G1a_R2_eq_k2_min"]))
    per_seed("G1b", "RankMe", f"±{g['G1b_rankme_rel_tol']:.0%} מ־{truth['rankme']:.3f}",
             lambda s: (r["dashboard"][s]["rankme"],
                        abs(r["dashboard"][s]["rankme"] - truth["rankme"]) <= g["G1b_rankme_rel_tol"] * truth["rankme"]))
    per_seed("G1c", "Spearman לקומוטטור האמיתי", f"≥ {g['G1c_comm_spearman_min']}",
             lambda s: (r["dashboard"][s]["commutator_spearman"],
                        r["dashboard"][s]["commutator_spearman"] >= g["G1c_comm_spearman_min"]))
    per_seed("G1d", "אנרגיה בדרגות ≥ 2, יחס לאמת", f"≥ {g['G1d_energy_frac_min']}",
             lambda s: (r["dashboard"][s]["energy_deg2plus"] / truth["energy_deg2plus"],
                        r["dashboard"][s]["energy_deg2plus"] >= g["G1d_energy_frac_min"] * truth["energy_deg2plus"]))

    def g2a(s):
        m = r["chains"][s]["4"]
        best = min(b["e_out"]["p50"] for b in m["baselines"].values())
        ratio = m["e_out"]["p50"] / best
        return ratio, ratio <= g["G2a_baseline_frac_max"]

    per_seed("G2a", "e_out(k=4) / הבסיס הטוב ביותר (חציונים)", f"≤ {g['G2a_baseline_frac_max']}", g2a)

    def g2b(s):
        m = r["chains"][s]["4"]
        r50 = m["e_out"]["p50"] / m["reencode"]["p50"]
        r90 = m["e_out"]["p90"] / m["reencode"]["p90"]
        return [r50, r90], max(r50, r90) <= g["G2b_reencode_mult_max"]

    per_seed("G2b", "e_out(k=4) / re-encode (חציון, אחוזון 90)", f"≤ {g['G2b_reencode_mult_max']:g}", g2b)
    ag = r["identifiability"].get("agreement")
    if ag:
        v = [ag["z2_global"]["p50"], ag["z2_global"]["p90"]]
        ok = v[0] <= g["G3a_agree_p50_max"] and v[1] <= g["G3a_agree_p90_max"]
        rows.append({"id": "G3a", "label": "התאמה בין הזרעים אחרי Z₂ גלובלית (חציון, אחוזון 90)",
                     "threshold": f"≤ {g['G3a_agree_p50_max']:.0e}, ≤ {g['G3a_agree_p90_max']:.0e}",
                     "values": {"both": v}, "pass": {"both": ok}})

    def g3b(s):
        q = min(r["chains"][s][str(k)]["routing"]["quotient"]["p50"] for k in (2, 3, 4))
        return q, q >= g["G3b_routing_quot_min"]

    per_seed("G3b", "מנת הניתוב, החציון הנמוך מבין k=2,3,4", f"≥ {g['G3b_routing_quot_min']}", g3b)

    def g3c(s):
        ratio = r["probe"][s]["chains"]["4"]["e_out"]["p50"] / r["chains"][s]["4"]["e_out"]["p50"]
        return ratio, ratio <= g["G3c_probe_mult_max"]

    per_seed("G3c", "e_out(k=4) של ה־probe / של D (חציונים)", f"≤ {g['G3c_probe_mult_max']:g}", g3c)
    passed = all(all(row["pass"].values()) for row in rows)
    return {"rows": rows, "pass": passed, "failed": [row["id"] for row in rows if not all(row["pass"].values())]}


# ---------- גרפים ----------

def plot_latent_vs_truth(singles: dict, r_ident: dict, c9: np.ndarray, outdir: Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    rng = np.random.default_rng(0)
    pick = rng.choice(len(c9), size=min(2000, len(c9)), replace=False)
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.4))
    for deg, ax in zip(range(1, M.N + 1), axes.ravel()):
        SE._style(ax)
        t = c9[pick, deg]
        for i, (s, Z) in enumerate(singles.items()):
            z = conj_np(Z) if r_ident["per_seed"][s]["z2"]["use_conj"] else Z
            ax.scatter(t, z[pick, deg], s=3, alpha=0.35, color=SE.SEED_COLORS[i], linewidths=0,
                       label=f"seed {s}", rasterized=True)
        lo, hi = float(t.min()), float(t.max())
        ax.plot([lo, hi], [lo, hi], color=SE.INK2, linestyle="--", linewidth=0.8)
        ax.set_title(f"degree {deg}", color=SE.INK, fontsize=9, loc="left")
        ax.xaxis.set_major_locator(MaxNLocator(4))
    for ax in axes[1]:
        ax.set_xlabel("true coefficient (P_8)")
    for ax in axes[:, 0]:
        ax.set_ylabel("learned latent")
    leg = axes[0, 0].legend(frameon=False, fontsize=8, labelcolor=SE.INK2, markerscale=3)
    for h in leg.legend_handles:
        h.set_alpha(1)
    fig.suptitle("Learned latent (after global Z2) vs true Chebyshev coefficients, 2,000 test maps "
                 "(dashed: y = x)", color=SE.INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(outdir / "latent_vs_truth.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return "latent_vs_truth.png"


# ---------- דוח ----------

_e, _pct = SE._e, SE._pct


def _fmt_gate_value(v) -> str:
    if isinstance(v, list):
        return " / ".join(_e(x) if abs(x) < 1e-2 or abs(x) >= 1e3 else f"{x:.3f}" for x in v)
    return _e(v) if abs(v) < 1e-2 else f"{v:.4f}"


def write_report(res: dict, path: Path) -> None:
    meta, cfg = res["meta"], res["config"]
    seeds = [str(s) for s in meta["seeds"]]
    ctrl = [str(s) for s in meta["control_seeds"]]
    L = []
    a = L.append
    a("# ספרינט 3b: בדיקת שפיות עם מפענח נלמד")
    a("")
    a(f"ריצה: commit `{meta['git_commit'][:10]}`{' (עם שינויים שלא נשמרו)' if meta['git_dirty'] else ''}, "
      f"זרעים {', '.join(seeds)}, {cfg['steps']:,} צעדים, batch {cfg['batch']}. "
      f"מפענח נלמד: MLP ‏9 → {cfg['dec_width']} → {cfg['dec_width']} → 64 ({meta['dec_params']:,} פרמטרים). "
      f"הדאטה והפיצולים זהים ל־3a. זמן כולל: {meta['seconds']:.0f} שניות על CPU.")
    a("")
    a(f"השער, ההחלטות שלא הופיעו בפרומפט והתחזית על הסימטריה האפינית רשומים מראש ב־`{SPEC}`. "
      f"ההטלה זהה ל־3a: `p = {M.P_CLAMP:g}`, ‏`r_max = {M.R_MAX}`.")
    a("")
    a("## שער היציאה (רשום מראש)")
    a("")
    gate = res["gate"]
    cols = seeds
    a("| # | קריטריון | סף | " + " | ".join(f"זרע {s}" for s in cols) + " | תוצאה |")
    a("|---|---|---|" + "---|" * len(cols) + "---|")
    for row in gate["rows"]:
        ok = all(row["pass"].values())
        if "both" in row["values"]:
            cells = [f"{_fmt_gate_value(row['values']['both'])} (זוג)"] + [""] * (len(cols) - 1)
        else:
            cells = [_fmt_gate_value(row["values"][s]) + ("" if row["pass"][s] else " ✗") for s in cols]
        a(f"| {row['id']} | {row['label']} | {row['threshold']} | " + " | ".join(cells)
          + f" | {'עבר' if ok else '**נכשל**'} |")
    a("")
    if gate["pass"]:
        a("**פסיקה: השער עבר.** כל הקריטריונים עברו בשני הזרעים.")
    else:
        a(f"**פסיקה: השער נכשל.** קריטריונים שנכשלו: {', '.join(gate['failed'])}.")
    a("")
    a("## 0. בדיקות")
    a("")
    a(f"`pytest stage_a/tests`: **{meta['pytest_summary']}**.")
    a("")
    a("## 1. מדדי הצלחה")
    a("")
    a("k=2 נמצא בהתפלגות האימון. k=3 ו־k=4 הם zero-shot. כל המדדים מנורמלים: 1 שווה לחיזוי הממוצע, ו־0 מושלם.")
    a("")
    a("- **e_lat, ‏R²_eq:** בקואורדינטות של המודל עצמו, מול `E(x_{1:k})`.")
    a("- **e_true:** מול מקדמי האמת `P_8 F_k`, אחרי Z₂ גלובלית. בלי יישור, ראו סעיף 2.")
    a("- **e_out, ‏re-encode:** דרך המפענח של אותו מודל. ‏re-encode הוא `D(E(x_{1:k}))`.")
    a("- **ביקורת מזווגת:** המפענח האנליטי של 3a עם לוח הזמנים של 3b (30,000 צעדים, ramp של 2,000, cosine אחרי ה־warmup).")
    a("- **3a (פורסם):** התוצאות מ־`results/sanity_3a`, עם 20,000 צעדים ו־cosine מצעד 0.")
    a("")
    s3a = res.get("sanity_3a")
    g1 = res.get("gate1_t")
    rows = [(f"3b, זרע {s}", res["chains"][s], res["identifiability"]["per_seed"][s]["e_true"]) for s in seeds]
    rows += [(f"ביקורת אנליטית, זרע {s}", res["control"][s]["chains"], None) for s in ctrl]
    rows += [("אורקל `P_8`", res["chains"]["p8"], None)]
    for k in (2, 3, 4):
        ks = str(k)
        a(f"### k={k}{' (בתוך ההתפלגות)' if k == 2 else ' (zero-shot)'}")
        a("")
        a("| מודל / בסיס | e_lat חציון | e_lat אחוזון 90 | R²_eq | e_true חציון | e_out חציון | e_out אחוזון 90 | re-encode חציון |")
        a("|---|---|---|---|---|---|---|---|")
        for name, ch, et in rows:
            m = ch[ks]
            etv = et[ks]["z2"]["p50"] if et else m.get("e_true", {}).get("p50")
            a(f"| {name} | {_e(m['e_lat']['p50'])} | {_e(m['e_lat']['p90'])} | {m['R2_eq']:.4f} | "
              f"{_e(etv) if etv is not None else '–'} | {_e(m['e_out']['p50'])} | {_e(m['e_out']['p90'])} | "
              f"{_e(m['reencode']['p50'])} |")
        if s3a:
            for s in ("0", "1"):
                m = s3a["chains"][s][ks]
                a(f"| 3a (פורסם), זרע {s} | {_e(m['e_lat']['p50'])} | {_e(m['e_lat']['p90'])} | {m['R2_eq']:.4f} | "
                  f"{_e(m['e_true']['p50'])} | {_e(m['e_out']['p50'])} | {_e(m['e_out']['p90'])} | "
                  f"{_e(m['reencode']['p50'])} |")
        bl = res["chains"][seeds[0]][ks]["baselines"]
        for bname, label in (("mean", "חיזוי הממוצע"), ("copy_first", "העתקת `E(x1)`"),
                             ("copy_last", f"העתקת `E(x{k})`")):
            m = bl[bname]
            a(f"| {label} (3b, זרע {seeds[0]}) | {_e(m['e_lat']['p50'])} | {_e(m['e_lat']['p90'])} | – | – | "
              f"{_e(m['e_out']['p50'])} | {_e(m['e_out']['p90'])} | – |")
        if g1:
            a(f"| `t({k})` משער 1 | – | – | – | {_e(g1[ks]['p50'])} | – | – | – |")
        a("")
        if k >= 3:
            a("פיזור בין סדרי הסוגריים (מנורמל כמו e_lat):")
            a("")
            a("| מודל | חציון | אחוזון 90 | אחוזון 99 | הסוגריים הטובים ביותר (חציון e_lat) |")
            a("|---|---|---|---|---|")
            for name, ch, _ in rows:
                m = ch[ks]
                best = min(m["bracketings"].items(), key=lambda kv: kv[1]["p50"])
                sp = m["bracket_spread"]
                a(f"| {name} | {_e(sp['p50'])} | {_e(sp['p90'])} | {_e(sp['p99'])} | `{best[0]}` ({_e(best[1]['p50'])}) |")
            a("")
    idf = res["identifiability"]
    a("## 2. זיהוי עד כדי Z₂")
    a("")
    a("Z₂ גלובלית: סימן אחד לכל זרע, שנבחר על 8,000 קודי המפות הבודדות ומוחל על כל k. "
      "ההצמדה האפינית `ψ(f) = φ∘f∘φ⁻¹` עם `φ(x) = ax + b` היא האבחון הנוסף מהספק. היא לא חלק מהשער.")
    a("")
    a("| מדד | " + " | ".join(f"זרע {s}" for s in seeds) + " |")
    a("|---|" + "---|" * len(seeds))
    ps = idf["per_seed"]
    a("| הסימן הגלובלי שנבחר | " + " | ".join("הצמדת Z₂" if ps[s]["z2"]["use_conj"] else "ישיר" for s in seeds) + " |")
    a("| מפות בודדות מול האמת, ישירות (חציון) | " + " | ".join(_e(ps[s]["singles_direct"]["p50"]) for s in seeds) + " |")
    a("| מפות בודדות מול האמת, אחרי Z₂ (חציון / אחוזון 90) | " + " | ".join(
        f"{_e(ps[s]['singles_z2']['p50'])} / {_e(ps[s]['singles_z2']['p90'])}" for s in seeds) + " |")
    for k in (2, 3, 4):
        a(f"| e_true(k={k}): ישירות / Z₂ / הצמדה אפינית (חציונים) | " + " | ".join(
            f"{_e(ps[s]['e_true'][str(k)]['direct']['p50'])} / {_e(ps[s]['e_true'][str(k)]['z2']['p50'])} / "
            f"{_e(ps[s]['e_true'][str(k)]['affine']['p50'])}" for s in seeds) + " |")
    a("| התאמה אפינית מול האמת: `a`, ‏`b` | " + " | ".join(
        f"{ps[s]['affine_fit']['a']:.4f}, {ps[s]['affine_fit']['b']:+.4f}" for s in seeds) + " |")
    a("| שארית אחרי ההתאמה האפינית (חציון / אחוזון 90) | " + " | ".join(
        f"{_e(ps[s]['affine_fit']['resid']['p50'])} / {_e(ps[s]['affine_fit']['resid']['p90'])}" for s in seeds) + " |")
    a("| R² של רגרסיה לינארית חופשית מהלטנט לאמת | " + " | ".join(f"{ps[s]['linear']['R2']:.5f}" for s in seeds) + " |")
    a("")
    ag = idf.get("agreement")
    if ag:
        a(f"**התאמה בין זרע {ag['pair'][0]} לזרע {ag['pair'][1]}** (מרחק בריבוע, מנורמל ב־`tr Cov` של קודי זרע {ag['pair'][0]}):")
        a("")
        a("| השוואה | חציון | אחוזון 90 | אחוזון 99 |")
        a("|---|---|---|---|")
        a(f"| ישירות | {_e(ag['direct']['p50'])} | {_e(ag['direct']['p90'])} | {_e(ag['direct']['p99'])} |")
        a(f"| Z₂ גלובלית ({'הצמדה' if ag['z2_global_use_conj'] else 'ישיר'}) | {_e(ag['z2_global']['p50'])} | "
          f"{_e(ag['z2_global']['p90'])} | {_e(ag['z2_global']['p99'])} |")
        a(f"| Z₂ לכל דוגמה בנפרד (להשוואה בלבד) | {_e(ag['z2_per_example']['p50'])} | "
          f"{_e(ag['z2_per_example']['p90'])} | {_e(ag['z2_per_example']['p99'])} |")
        af = ag["affine"]
        a(f"| הצמדה אפינית גלובלית (`a = {af['a']:.4f}`, ‏`b = {af['b']:+.4f}`) | {_e(af['resid']['p50'])} | "
          f"{_e(af['resid']['p90'])} | {_e(af['resid']['p99'])} |")
        a("")
        a(f"ההצמדה לכל דוגמה בנפרד קרובה יותר ב־{_pct(ag['per_example_conj_share'])} מהמפות.")
        a("")
    a("![הלטנט הנלמד מול מקדמי האמת](latent_vs_truth.png)")
    a("")
    a("## 3. האם המפענח בולע שגיאות אלגברה")
    a("")
    a("**יחס ניתוב.** ‏`‖D(Ĉ_k) − D(E(x_{1:k}))‖ / ‖Ĉ_k − E(x_{1:k})‖`, לכל שרשרת. "
      "הרווח האנליטי הוא אותו יחס עם המפענח האנליטי `V` על אותו הפרש בדיוק. "
      "מנה של 1 פירושה שהמפענח מעביר את שגיאת הלטנט כמו מפענח צ'בישב. מנה קטנה פירושה שהוא מועך אותה.")
    a("")
    a("| זרע | k | יחס גולמי: חציון / אחוזון 90 | רווח אנליטי: חציון | מנה: חציון / אחוזון 10 / אחוזון 90 |")
    a("|---|---|---|---|---|")
    for s in seeds:
        for k in (2, 3, 4):
            rt = res["chains"][s][str(k)]["routing"]
            a(f"| {s} | {k} | {rt['gain']['p50']:.3f} / {rt['gain']['p90']:.3f} | {rt['gain_analytic']['p50']:.3f} | "
              f"{rt['quotient']['p50']:.3f} / {rt['quotient']['p10']:.3f} / {rt['quotient']['p90']:.3f} |")
    a("")
    a("**קריאה אנליטית של הלטנט הנלמד.** ‏`e_out` (חציון) כשמפענחים את `Ĉ_k` עם D, ולעומת זאת עם המפענח האנליטי "
      "אחרי Z₂ גלובלית או אחרי ההצמדה האפינית שהותאמה:")
    a("")
    a("| זרע | k | דרך D | אנליטי אחרי Z₂ | אנליטי אחרי הצמדה אפינית |")
    a("|---|---|---|---|---|")
    for s in seeds:
        for k in (2, 3, 4):
            ar = res["analytic_readout"][s][str(k)]
            a(f"| {s} | {k} | {_e(res['chains'][s][str(k)]['e_out']['p50'])} | {_e(ar['z2']['p50'])} | {_e(ar['affine']['p50'])} |")
    a("")
    a(f"**Probe Decoder.** ‏E ו־C קפואים. MLP חדש: ‏9 → {cfg['probe_width']} × {cfg['probe_depth']} → 64 "
      f"({res['probe'][seeds[0]]['n_params']:,} פרמטרים), מאומן על `E(x)` של מפות k=1,2 מהאימון בלבד, בלי L_comp, "
      f"{cfg['probe_steps']:,} צעדים. הוא אף פעם לא רואה פלט של C.")
    a("")
    a("| זרע | ולידציה של ה־probe (שחזור) | k | e_out: ‏D / probe (חציונים) | יחס probe / D | re-encode: ‏D / probe |")
    a("|---|---|---|---|---|---|")
    for s in seeds:
        pr = res["probe"][s]
        for k in (2, 3, 4):
            d_, p_ = res["chains"][s][str(k)], pr["chains"][str(k)]
            a(f"| {s} | {_e(pr['val_best'])} (צעד {pr['best_step']}) | {k} | {_e(d_['e_out']['p50'])} / {_e(p_['e_out']['p50'])} | "
              f"{p_['e_out']['p50'] / d_['e_out']['p50']:.2f} | {_e(d_['reencode']['p50'])} / {_e(p_['reencode']['p50'])} |")
    a("")
    a("## 4. לוח ניטור קריסה")
    a("")
    a("על הקודים של 8,000 המפות הבודדות בסט המבחן. Z₂ לא משנה אף מדד כאן. "
      f"היעקוביאנים מחושבים על {N_JAC:,} זוגות, `C(z2, z1)` עם z1 פנימי, בנורמת ספקטרום.")
    a("")
    dash = res["dashboard"]
    dcols = seeds + [f"c{s}" for s in ctrl] + ["truth"]
    names = {**{s: f"3b, זרע {s}" for s in seeds}, **{f"c{s}": f"ביקורת, זרע {s}" for s in ctrl}, "truth": "אמת `P_8`"}
    a("| מדד | " + " | ".join(names[c] for c in dcols) + " |")
    a("|---|" + "---|" * len(dcols))

    def drow(label, fn):
        a(f"| {label} | " + " | ".join(fn(dash[c]) for c in dcols) + " |")

    drow("RankMe (מתוך 9)", lambda d: f"{d['rankme']:.3f}")
    drow("אנרגיה בדרגות ≥ 2 (ממוצע)", lambda d: f"{d['energy_deg2plus']:.4f}")
    drow("מרחק לקבוע `‖c_{1..8}‖` (חציון)", lambda d: f"{d['dist_to_constant_p50']:.4f}")
    drow("מרחק ל־`e_1` (חציון)", lambda d: f"{d['dist_to_e1_p50']:.4f}")
    drow("קומוטטור (חציון)", lambda d: f"{d['commutator_p50']:.4f}")
    drow("יחס לקומוטטור האמיתי (חציונים)", lambda d: f"{d['commutator_ratio']:.3f}")
    drow("מתאם Spearman לקומוטטור האמיתי", lambda d: f"{d['commutator_spearman']:.4f}")
    drow("`‖∂C/∂z_inner‖` (חציון / אחוזון 90)", lambda d: f"{d['jac_inner']['p50']:.3f} / {d['jac_inner']['p90']:.3f}")
    drow("`‖∂C/∂z_outer‖` (חציון / אחוזון 90)", lambda d: f"{d['jac_outer']['p50']:.3f} / {d['jac_outer']['p90']:.3f}")
    a("")
    a("סטיית תקן לכל דרגה, ויחס לאמת. רצפת השונות אוכפת יחס של לפחות 0.5 בדרגות 1–8:")
    a("")
    a("| דרגה | " + " | ".join(names[c] for c in seeds) + " | אמת `P_8` |")
    a("|---|" + "---|" * len(seeds) + "---|")
    for d in range(M.N + 1):
        t = dash["truth"]["std_per_degree"][d]
        a(f"| {d} | " + " | ".join(f"{dash[s]['std_per_degree'][d]:.4f} ({dash[s]['std_per_degree'][d] / t:.2f})"
                                   for s in seeds) + f" | {t:.4f} |")
    a("")
    a("## 5. יציבות אימון")
    a("")
    tr = {**{s: res["training"][s] for s in seeds}, **{f"c{s}": res["control"][s]["training"] for s in ctrl}}
    tcols = seeds + [f"c{s}" for s in ctrl]
    a("| מדד | " + " | ".join(names[c] for c in tcols) + " |")
    a("|---|" + "---|" * len(tcols))

    def trow(label, fn):
        a(f"| {label} | " + " | ".join(fn(tr[c]) for c in tcols) + " |")

    trow("צעד מעבר ה־warmup", lambda h: str(h["switch_step"]))
    trow("חלון המעבר (ramp + 200)", lambda h: f"{h['summary']['transition_window'][0]}–{h['summary']['transition_window'][1]}"
         if h["summary"]["transition_window"] else "–")
    trow("ה־checkpoint שנבחר (צעד)", lambda h: str(h["best_step"]))
    trow("שיעור clipping, כל האימון", lambda h: _pct(h["summary"]["clip_rate_all"]))
    trow("שיעור clipping, אחרי ה־warmup", lambda h: _pct(h["summary"]["clip_rate_after_warmup"])
         if h["summary"]["clip_rate_after_warmup"] is not None else "–")
    trow("נורמת גרדיאנט: חציון", lambda h: f"{h['summary']['median_grad_norm']:.3f}")
    trow("נורמת גרדיאנט: מקסימום (צעד)", lambda h: f"{h['summary']['max_grad_norm']:.2f} ({h['summary']['max_grad_norm_step']})")
    trow(f"קפיצות (> פי {cfg['spike_factor']:g} מהחציון של 200 הצעדים הקודמים): סך הכול",
         lambda h: str(h["summary"]["n_spikes"]))
    trow("…מהן בחלון המעבר", lambda h: str(len(h["summary"]["spikes_transition"])))
    trow("…מהן מחוץ לחלון המעבר", lambda h: str(len(h["summary"]["spikes_other"])))
    trow("אחוזון 99 של הפסד לזוג: מקסימום על כל האימון", lambda h: _e(h["summary"]["p99_max"]))
    trow("אחוזון 99 של הפסד לזוג: 100 הצעדים האחרונים", lambda h: _e(h["summary"]["p99_last_interval"]))

    def val_at_best(h):
        target = h["best_step"] or h["val"][-1]["step"]
        v = next(r for r in h["val"] if r["step"] == target)
        return " / ".join(_e(v[k]) for k in ("rec", "eq", "comp"))

    trow("ולידציה ב־checkpoint: ‏L_rec / L_eq / L_comp", val_at_best)
    a("")
    if s3a:
        t3 = s3a["training"]
        a("להשוואה, 3a (פורסם, ramp של 1,000 צעדים): קפיצות בחלון המעבר "
          + ", ".join(f"{len(t3[s]['summary']['spikes_transition'])} בזרע {s}" for s in ("0", "1"))
          + "; מחוץ לחלון "
          + ", ".join(f"{len(t3[s]['summary']['spikes_other'])} בזרע {s}" for s in ("0", "1")) + ".")
        a("")
    for s in seeds:
        sp = tr[s]["summary"]["spikes_other"]
        if sp:
            a(f"קפיצות מחוץ לחלון המעבר ב־3b, זרע {s}, בצעדים: {', '.join(map(str, sp[:20]))}{' …' if len(sp) > 20 else ''}.")
    a("")
    a("## גרפים")
    a("")
    a("![עקומות ההפסד](train_curves.png)")
    a("")
    a("![יציבות הגרדיאנט](grad_stability.png)")
    a("")
    path.write_text("\n".join(L), encoding="utf-8")


# ---------- הכול ----------

@torch.no_grad()
def write_all(out: Path, cfg, runs: dict, probes: dict, control: dict, test, norms, seconds: float) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    chains, dash, singles, preds, probe_res, readout, ctrl_res = {}, {}, {}, {}, {}, {}, {}
    for s, (model, _) in runs.items():
        s_ = str(s)
        zs = [model.encode(x) for x in test.xs]
        zk = [model.encode(x) for x in test.xk]
        chains[s_], preds[s_] = chain_metrics_3b(zs, zk, test, model.decode)
        dash[s_] = dashboard_3b(zs, test)
        singles[s_] = np.concatenate([SE._np(z) for z in zs])
        probe, ph = probes[s]
        pch, _ = chain_metrics_3b(zs, zk, test, probe)
        probe_res[s_] = {**ph, "chains": pch}
    for s, (model, hist) in control.items():
        zs = [model.encode(x) for x in test.xs]
        zk = [model.encode(x) for x in test.xk]
        cch, cpred = chain_metrics_3b(zs, zk, test, model.decode)
        for k in range(1, 5):
            cch[k]["e_true"] = quant(sq_err(cpred[k], test.truth[k - 1], tr_cov(test.truth[k - 1])))
        dash[f"c{s}"] = dashboard_3b(zs, test)
        ctrl_res[str(s)] = {"chains": cch, "training": {k: v for k, v in hist.items() if k != "step_log"}}
    zs_p8 = [torch.tensor(c, dtype=torch.float32) for c in test.c9]
    chains["p8"], p8pred = chain_metrics_3b(zs_p8, [torch.tensor(t, dtype=torch.float32) for t in test.truth],
                                            test, analytic_decode)
    for k in range(1, 5):
        chains["p8"][k]["e_true"] = quant(sq_err(p8pred[k], test.truth[k - 1], tr_cov(test.truth[k - 1])))
    dash["truth"] = dashboard_3b(zs_p8, test)
    ident = identifiability(singles, preds, test)
    for s_ in singles:
        ps = ident["per_seed"][s_]
        align = conj_np if ps["z2"]["use_conj"] else (lambda z: z)
        aa, bb = ps["affine_fit"]["a"], ps["affine_fit"]["b"]
        readout[s_] = {}
        for k in range(1, 5):
            x = SE._np(test.xk[k - 1])
            varx = float(x.var(0).mean())
            p = preds[s_][k]
            readout[s_][k] = {"z2": quant(((align(p) @ V64.T - x) ** 2).mean(1) / varx),
                              "affine": quant(((affine_np(p, 1.0 / aa, -bb / aa) @ V64.T - x) ** 2).mean(1) / varx)}
    gate1_t = None
    if SE.GATE1_JSON.exists():
        g = json.loads(SE.GATE1_JSON.read_text(encoding="utf-8"))
        gate1_t = {k: g["core"]["t"][k] for k in ("2", "3", "4")}
    s3a = None
    if SANITY_3A_JSON.exists():
        j = json.loads(SANITY_3A_JSON.read_text(encoding="utf-8"))
        s3a = {"chains": {s: j["chains"][s] for s in ("0", "1")},
               "training": {s: j["training"][s] for s in ("0", "1")}, "git_commit": j["meta"]["git_commit"]}
    any_model = next(iter(runs.values()))[0]
    res = {
        "meta": {"git_commit": _git("rev-parse", "HEAD"),
                 "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
                 "seeds": list(runs), "control_seeds": list(control), "seconds": seconds,
                 "pytest_summary": SE._pytest_summary(),
                 "dec_params": sum(p.numel() for p in any_model.decoder.parameters()),
                 "enc_params": sum(p.numel() for p in any_model.encoder.parameters()),
                 "spec": SPEC, "gate_thresholds": GATE,
                 "clamp": {"formula": "r_out = r / (1 + (r/r_max)**p)**(1/p)", "p": M.P_CLAMP, "r_max": M.R_MAX},
                 "norms": {"var_x": norms.var_x, "var_x12": norms.var_x12, "gamma": norms.gamma.tolist()},
                 "versions": {"python": platform.python_version(), "numpy": np.__version__,
                              "torch": torch.__version__}},
        "config": asdict(cfg),
        "chains": chains, "dashboard": dash, "identifiability": ident, "analytic_readout": readout,
        "probe": probe_res, "control": ctrl_res, "gate1_t": gate1_t, "sanity_3a": s3a,
        "training": {str(s): {k: v for k, v in h.items() if k != "step_log"} for s, (_, h) in runs.items()},
    }
    res["plots"] = SE.make_plots(runs, cfg, out)
    res["plots"].append(plot_latent_vs_truth(singles, ident, np.concatenate(test.c9), out))
    res_json = _jsonable(res)
    res_json["gate"] = evaluate_gate(res_json)
    (out / "sanity_3b.json").write_text(json.dumps(res_json, ensure_ascii=False, indent=1), encoding="utf-8")
    write_report(res_json, out / "sanity_3b_report.md")
    return res_json
