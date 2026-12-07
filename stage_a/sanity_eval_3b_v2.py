"""הערכה, שער רשום מראש ודוח לספרינט 3b-v2. נשען על הכלים של 3b ועל אבחון הלטנט."""
from __future__ import annotations

import json
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from stage_a import diag_latent as DL
from stage_a import models as M
from stage_a import sanity_eval as SE
from stage_a import sanity_eval_3b as S3
from stage_a.oracle_eval import _git, _jsonable, quant, sq_err, tr_cov

SPEC = "docs/specs/2026-12-07-stage-a-sprint3b-v2.md"
RES_3B = Path("results/sanity_3b")
GATE = {"G1a_R2_eq_k2_min": 0.98, "G1b_rankme_rel_tol": 0.10, "G1b_comm_spearman_min": 0.95,
        "G1b_energy_frac_min": 0.5, "G1b_hf_std_ratio_max": 5.0, "G1b_hf_degrees": [6, 7, 8],
        "G1b_spread_frac_of_3b_max": 0.1, "G2a_baseline_frac_max": 0.1, "G2b_reencode_mult_max": 5.0,
        "G3b_routing_quot_min": 0.5, "G3c_probe_mult_max": 2.0}
_e, _pct = SE._e, SE._pct


# ---------- שער ----------

def evaluate_gate(r: dict) -> dict:
    g, seeds = GATE, [str(s) for s in r["meta"]["seeds"]]
    truth, ref = r["dashboard"]["truth"], r.get("ref_3b")
    rows = []

    def per_seed(gid, label, thr, fn):
        vals, oks = {}, {}
        for s in seeds:
            vals[s], oks[s] = fn(s)
        rows.append({"id": gid, "label": label, "threshold": thr, "values": vals, "pass": oks})

    per_seed("G1a", "R²_eq(k=2)", f"≥ {g['G1a_R2_eq_k2_min']}",
             lambda s: (r["chains"][s]["2"]["R2_eq"], r["chains"][s]["2"]["R2_eq"] >= g["G1a_R2_eq_k2_min"]))
    per_seed("G1b-i", "RankMe", f"±{g['G1b_rankme_rel_tol']:.0%} מ־{truth['rankme']:.3f}",
             lambda s: (r["dashboard"][s]["rankme"],
                        abs(r["dashboard"][s]["rankme"] - truth["rankme"]) <= g["G1b_rankme_rel_tol"] * truth["rankme"]))
    per_seed("G1b-ii", "Spearman לקומוטטור האמיתי", f"≥ {g['G1b_comm_spearman_min']}",
             lambda s: (r["dashboard"][s]["commutator_spearman"],
                        r["dashboard"][s]["commutator_spearman"] >= g["G1b_comm_spearman_min"]))
    per_seed("G1b-iii", "אנרגיה בדרגות ≥ 2, יחס לאמת", f"≥ {g['G1b_energy_frac_min']}",
             lambda s: (r["dashboard"][s]["energy_deg2plus"] / truth["energy_deg2plus"],
                        r["dashboard"][s]["energy_deg2plus"] >= g["G1b_energy_frac_min"] * truth["energy_deg2plus"]))

    def hf(s):
        ratios = [r["dashboard"][s]["std_per_degree"][k] / truth["std_per_degree"][k] for k in g["G1b_hf_degrees"]]
        return max(ratios), max(ratios) <= g["G1b_hf_std_ratio_max"]

    per_seed("G1b-iv", "std(c_k)/std_אמת, המקסימום על k=6,7,8", f"≤ {g['G1b_hf_std_ratio_max']:g}", hf)

    def spread(s):
        if not ref:
            return float("nan"), False
        ratio = r["chains"][s]["4"]["bracket_spread"]["p50"] / ref["chains"][s]["4"]["bracket_spread"]["p50"]
        return ratio, ratio <= g["G1b_spread_frac_of_3b_max"]

    per_seed("G1b-v", "פיזור סוגריים ב־k=4 חלקי 3b באותו זרע (חציונים)", f"≤ {g['G1b_spread_frac_of_3b_max']}", spread)

    def g2a(s):
        m = r["chains"][s]["4"]
        ratio = m["e_out"]["p50"] / min(b["e_out"]["p50"] for b in m["baselines"].values())
        return ratio, ratio <= g["G2a_baseline_frac_max"]

    per_seed("G2a", "e_out(k=4) / הבסיס הטוב ביותר (חציונים)", f"≤ {g['G2a_baseline_frac_max']}", g2a)

    def g2b(s):
        m = r["chains"][s]["4"]
        r50, r90 = m["e_out"]["p50"] / m["reencode"]["p50"], m["e_out"]["p90"] / m["reencode"]["p90"]
        return [r50, r90], max(r50, r90) <= g["G2b_reencode_mult_max"]

    per_seed("G2b", "e_out(k=4) / re-encode (חציון, אחוזון 90)", f"≤ {g['G2b_reencode_mult_max']:g}", g2b)

    def g3b(s):
        q = min(r["chains"][s][str(k)]["routing"]["quotient"]["p50"] for k in (2, 3, 4))
        return q, q >= g["G3b_routing_quot_min"]

    per_seed("G3b", "מנת הניתוב, החציון הנמוך מבין k=2,3,4", f"≥ {g['G3b_routing_quot_min']}", g3b)

    def g3c(s):
        ratio = r["probe"][s]["chains"]["4"]["e_out"]["p50"] / r["chains"][s]["4"]["e_out"]["p50"]
        return ratio, ratio <= g["G3c_probe_mult_max"]

    per_seed("G3c", "e_out(k=4) של ה־probe / של D (חציונים)", f"≤ {g['G3c_probe_mult_max']:g}", g3c)
    by_id = {row["id"]: row for row in rows}
    top = ["G1a", "G1b", "G2a", "G2b", "G3b", "G3c"]

    def ok(gid, s):
        if gid == "G1b":
            return all(by_id[f"G1b-{x}"]["pass"][s] for x in ("i", "ii", "iii", "iv", "v"))
        return by_id[gid]["pass"][s]

    def ok_lenient(s):
        coll = all(by_id[f"G1b-{x}"]["pass"][s] for x in ("i", "ii", "iii"))
        hfr = all(by_id[f"G1b-{x}"]["pass"][s] for x in ("iv", "v"))
        return coll or hfr

    failed = [gid for gid in top if not all(ok(gid, s) for s in seeds)]
    g1b_lenient = all(ok_lenient(s) for s in seeds)
    lenient_failed = [gid for gid in failed if not (gid == "G1b" and g1b_lenient)]
    return {"rows": rows, "pass": not failed, "failed": failed,
            "g1b_strict": {s: ok("G1b", s) for s in seeds}, "g1b_lenient": {s: ok_lenient(s) for s in seeds},
            "pass_lenient_reading": not lenient_failed}


# ---------- דוח ----------

def _fmt(v) -> str:
    if isinstance(v, list):
        return " / ".join(f"{x:.3f}" for x in v)
    if v != v:
        return "–"
    return _e(v) if abs(v) < 1e-2 else f"{v:.4f}"


def write_report(res: dict, path: Path) -> None:
    meta, cfg, ref = res["meta"], res["config"], res.get("ref_3b")
    seeds = [str(s) for s in meta["seeds"]]
    L = []
    a = L.append
    a("# ספרינט 3b-v2: ריצת תיקון למפענח הנלמד")
    a("")
    a(f"ריצה: commit `{meta['git_commit'][:10]}`{' (עם שינויים שלא נשמרו)' if meta['git_dirty'] else ''}, "
      f"זרעים {', '.join(seeds)}, {cfg['steps']:,} צעדים, batch {cfg['batch']}. "
      f"`λ_reg = {cfg['lam_reg']:g}` (נבחר ב־sweep). זמן כולל: {meta['seconds']:.0f} שניות על CPU.")
    a("")
    a(f"השער, כלל הבחירה של `λ_reg` וההחלטות שלא הופיעו בפרומפט רשומים מראש ב־`{SPEC}`.")
    a("")
    a("השינויים מול 3b:")
    a("- התניה ספקטרלית `w_k = 1/(1 + (k/2)²)` על הפלט הגולמי של המקודד, לפני ההטלה.")
    a(f"- warmup קבוע של {cfg['warmup_fixed']} צעדים, ואחריו ramp של {cfg['ramp']:,} צעדים.")
    a(f"- רצפת שונות גלובלית: `tr Cov(z) ≥ {cfg['var_trace_min']}`, בלי LSQ ובלי שום נתון אמת באימון.")
    a("- ‏`λ_reg` נבחר ב־sweep.")
    a("")
    gate = res["gate"]
    a("## שער היציאה (רשום מראש)")
    a("")
    a("| # | תנאי | סף | " + " | ".join(f"זרע {s}" for s in seeds) + " | תוצאה |")
    a("|---|---|---|" + "---|" * len(seeds) + "---|")
    for row in gate["rows"]:
        cells = [_fmt(row["values"][s]) + ("" if row["pass"][s] else " ✗") for s in seeds]
        a(f"| {row['id']} | {row['label']} | {row['threshold']} | " + " | ".join(cells)
          + f" | {'עבר' if all(row['pass'].values()) else '**נכשל**'} |")
    a("")
    if gate["pass"]:
        a("**פסיקה: השער עבר.** כל התנאים עברו בשני הזרעים.")
    else:
        a(f"**פסיקה: השער נכשל.** תנאים שנכשלו: {', '.join(gate['failed'])}.")
    if gate["pass"] != gate["pass_lenient_reading"]:
        a("")
        a(f"בקריאה המקלה של G1b ('או' בין אי־קריסה לריסון תדרים גבוהים) הפסיקה הייתה "
          f"{'עובר' if gate['pass_lenient_reading'] else 'נכשל'}. הפסיקה הרשמית היא לפי הקריאה הרשומה בספק ('וגם').")
    a("")
    a("## 0. בדיקות")
    a("")
    a(f"`pytest stage_a/tests`: **{meta['pytest_summary']}**.")
    a("")
    a("## 1. בחירת `λ_reg` (זרע 0, ולידציה של k=2 בלבד)")
    a("")
    a("| `λ_reg` | צעד ה־checkpoint | ולידציה: L_rec / L_eq / L_comp | select | אנרגיה בדרגות ≥ 2 (ולידציה) | כשיר (≥ 0.10) | נבחר |")
    a("|---|---|---|---|---|---|---|")
    for row in res["sweep"]["rows"]:
        v = row["val"]
        a(f"| {row['lam_reg']:g} | {row['best_step']} | {_e(v['rec'])} / {_e(v['eq'])} / {_e(v['comp'])} | "
          f"{_e(v['select'])} | {row['energy_val']:.3f} | {'כן' if row['eligible'] else 'לא'} | "
          f"{'✓' if row['lam_reg'] == res['sweep']['lam_reg'] else ''} |")
    a("")
    if not res["sweep"]["any_eligible"]:
        a("אף ערך לא היה כשיר. לפי הכלל, נבחר ה־select הנמוך ביותר מבין כולם.")
        a("")
    a("## 2. מדדי הצלחה")
    a("")
    a("k=2 בתוך ההתפלגות, k=3 ו־k=4 zero-shot. ‏e_true אחרי Z₂ גלובלית. "
      "השורות של 3b ושל הביקורת האנליטית לקוחות מ־`results/sanity_3b/sanity_3b.json`.")
    a("")
    rows = [(f"3b-v2, זרע {s}", res["chains"][s], res["identifiability"]["per_seed"][s]["e_true"]) for s in seeds]
    if ref:
        rows += [(f"3b, זרע {s}", ref["chains"][s], ref["identifiability"]["per_seed"][s]["e_true"]) for s in ("0", "1")]
        rows += [(f"ביקורת אנליטית (3b), זרע {s}", ref["control"][s]["chains"], None) for s in ("0", "1")]
    rows += [("אורקל `P_8`", res["chains"]["p8"], None)]
    for k in (2, 3, 4):
        ks = str(k)
        a(f"### k={k}{' (בתוך ההתפלגות)' if k == 2 else ' (zero-shot)'}")
        a("")
        a("| מודל / בסיס | e_lat חציון | R²_eq | e_true חציון | e_out חציון | e_out אחוזון 90 | re-encode חציון | פיזור סוגריים חציון |")
        a("|---|---|---|---|---|---|---|---|")
        for name, ch, et in rows:
            m = ch[ks]
            etv = et[ks]["z2"]["p50"] if et else m.get("e_true", {}).get("p50")
            sp = _e(m["bracket_spread"]["p50"]) if "bracket_spread" in m else "–"
            a(f"| {name} | {_e(m['e_lat']['p50'])} | {m['R2_eq']:.4f} | {_e(etv) if etv is not None else '–'} | "
              f"{_e(m['e_out']['p50'])} | {_e(m['e_out']['p90'])} | {_e(m['reencode']['p50'])} | {sp} |")
        bl = res["chains"][seeds[0]][ks]["baselines"]
        for bname, label in (("mean", "חיזוי הממוצע"), ("copy_first", "העתקת `E(x1)`"),
                             ("copy_last", f"העתקת `E(x{k})`")):
            m = bl[bname]
            a(f"| {label} (3b-v2, זרע {seeds[0]}) | {_e(m['e_lat']['p50'])} | – | – | {_e(m['e_out']['p50'])} | "
              f"{_e(m['e_out']['p90'])} | – | – |")
        if res.get("gate1_t"):
            a(f"| `t({k})` משער 1 | – | – | {_e(res['gate1_t'][ks]['p50'])} | – | – | – | – |")
        a("")
    a("## 3. אבחון סימטריה (לא חלק מהשער)")
    a("")
    idf = res["identifiability"]
    ps = idf["per_seed"]
    cols = [("v2", s, ps[s]) for s in seeds]
    if ref:
        cols += [("3b", s, ref["identifiability"]["per_seed"][s]) for s in ("0", "1")]
    a("**מול האמת `P_8`** (מפות בודדות, מנורמל ב־`tr Cov` של היעד):")
    a("")
    a("| מדד | " + " | ".join(f"{t}, זרע {s}" for t, s, _ in cols) + " |")
    a("|---|" + "---|" * len(cols))
    a("| הסימן הגלובלי | " + " | ".join("הצמדה" if p["z2"]["use_conj"] else "ישיר" for _, _, p in cols) + " |")
    a("| אחרי Z₂ גלובלית (חציון) | " + " | ".join(_e(p["singles_z2"]["p50"]) for _, _, p in cols) + " |")
    a("| הצמדה אפינית: `a`, ‏`b` | " + " | ".join(f"{p['affine_fit']['a']:.3f}, {p['affine_fit']['b']:+.3f}" for _, _, p in cols) + " |")
    a("| שארית אחרי הצמדה אפינית (חציון) | " + " | ".join(_e(p["affine_fit"]["resid"]["p50"]) for _, _, p in cols) + " |")
    a("| R² לינארי חופשי | " + " | ".join(f"{p['linear']['R2']:.5f}" for _, _, p in cols) + " |")
    for k in (2, 4):
        a(f"| e_true(k={k}) אחרי Z₂ / אחרי הצמדה אפינית | " + " | ".join(
            f"{_e(p['e_true'][str(k)]['z2']['p50'])} / {_e(p['e_true'][str(k)]['affine']['p50'])}" for _, _, p in cols) + " |")
    a("")
    ag = idf.get("agreement")
    if ag:
        ag3 = ref["identifiability"].get("agreement") if ref else None
        a("**בין זרע 0 לזרע 1** (מנורמל ב־`tr Cov` של קודי זרע 0):")
        a("")
        a("| השוואה | 3b-v2: חציון / אחוזון 90 | 3b: חציון / אחוזון 90 |")
        a("|---|---|---|")
        for key, label in (("direct", "ישירות"), ("z2_global", "Z₂ גלובלית"), ("z2_per_example", "Z₂ לכל דוגמה (להשוואה)")):
            other = f"{_e(ag3[key]['p50'])} / {_e(ag3[key]['p90'])}" if ag3 else "–"
            a(f"| {label} | {_e(ag[key]['p50'])} / {_e(ag[key]['p90'])} | {other} |")
        af = ag["affine"]
        other = (f"{_e(ag3['affine']['resid']['p50'])} / {_e(ag3['affine']['resid']['p90'])}" if ag3 else "–")
        a(f"| הצמדה אפינית (`a = {af['a']:.3f}`, ‏`b = {af['b']:+.3f}`) | {_e(af['resid']['p50'])} / {_e(af['resid']['p90'])} | {other} |")
        a("")
    dg, dg3 = res["latent_diag"], res.get("latent_diag_3b")
    a("**retract על תת־קטע.** התאמה גלובלית של `f̃(a·t + c) ≈ α·f(t) + β` על כל מפות המבחן. "
      "retract מדויק `f̃ = φ∘f∘q` נותן `α = a` ו־`β = c`.")
    a("")
    dcols = [("v2", s, dg["per_seed"][s]) for s in dg["per_seed"]]
    if dg3:
        dcols += [("3b", s, dg3["per_seed"][s]) for s in dg3["per_seed"]]
    a("| מדד | " + " | ".join(f"{t}, זרע {s}" for t, s, _ in dcols) + " |")
    a("|---|" + "---|" * len(dcols))
    a("| `a`, ‏`c` | " + " | ".join(f"{p['free']['a']:.3f}, {p['free']['c']:+.3f}" for _, _, p in dcols) + " |")
    a("| `α`, ‏`β` | " + " | ".join(f"{p['free']['alpha']:.3f}, {p['free']['beta']:+.3f}" for _, _, p in dcols) + " |")
    a("| שארית חופשית (חציון) | " + " | ".join(_e(p["free"]["resid"]["p50"]) for _, _, p in dcols) + " |")
    a("| קריאה על כל [-1,1] אחרי Z₂ (חציון) | " + " | ".join(_e(p["full_interval_z2"]["p50"]) for _, _, p in dcols) + " |")
    a("| זנב הקומפוזיציה, יחס לאמת (חציונים) | " + " | ".join(f"{p['tail_ratio_p50']:.1f}" for _, _, p in dcols) + " |")
    a("")
    a("![הפונקציות הלטנטיות של 3b-v2](latent_functions_diag.png)")
    a("")
    a("![הלטנט מול מקדמי האמת](latent_vs_truth.png)")
    a("")
    a("## 4. האם המפענח בולע שגיאות אלגברה")
    a("")
    a("| זרע | k | מנת ניתוב: חציון / אחוזון 10 | e_out: ‏D / probe (חציונים) | re-encode: ‏D / probe | קריאה אנליטית אחרי Z₂ |")
    a("|---|---|---|---|---|---|")
    for s in seeds:
        for k in (2, 3, 4):
            ks = str(k)
            rt, d_, p_ = res["chains"][s][ks]["routing"], res["chains"][s][ks], res["probe"][s]["chains"][ks]
            a(f"| {s} | {k} | {rt['quotient']['p50']:.3f} / {rt['quotient']['p10']:.3f} | "
              f"{_e(d_['e_out']['p50'])} / {_e(p_['e_out']['p50'])} | {_e(d_['reencode']['p50'])} / {_e(p_['reencode']['p50'])} | "
              f"{_e(res['analytic_readout'][s][ks]['z2']['p50'])} |")
    a("")
    a("## 5. לוח ניטור קריסה")
    a("")
    dash = res["dashboard"]
    dcols = [(f"3b-v2, זרע {s}", dash[s]) for s in seeds]
    if ref:
        dcols += [(f"3b, זרע {s}", ref["dashboard"][s]) for s in ("0", "1")]
    dcols += [("אמת `P_8`", dash["truth"])]
    a("| מדד | " + " | ".join(n for n, _ in dcols) + " |")
    a("|---|" + "---|" * len(dcols))

    def drow(label, fn):
        a(f"| {label} | " + " | ".join(fn(d) for _, d in dcols) + " |")

    drow("RankMe", lambda d: f"{d['rankme']:.3f}")
    drow("אנרגיה בדרגות ≥ 2", lambda d: f"{d['energy_deg2plus']:.4f}")
    drow("מרחק לקבוע (חציון)", lambda d: f"{d['dist_to_constant_p50']:.4f}")
    drow("מרחק ל־`e_1` (חציון)", lambda d: f"{d['dist_to_e1_p50']:.4f}")
    drow("יחס לקומוטטור האמיתי", lambda d: f"{d['commutator_ratio']:.3f}")
    drow("Spearman לקומוטטור", lambda d: f"{d['commutator_spearman']:.4f}")
    drow("`‖∂C/∂z_inner‖` (חציון)", lambda d: f"{d['jac_inner']['p50']:.3f}")
    a("")
    a("סטיית תקן לכל דרגה (ובסוגריים: יחס לאמת):")
    a("")
    a("| דרגה | " + " | ".join(n for n, _ in dcols[:-1]) + " | אמת |")
    a("|---|" + "---|" * len(dcols))
    t = dash["truth"]["std_per_degree"]
    for d in range(M.N + 1):
        a(f"| {d} | " + " | ".join(f"{dd['std_per_degree'][d]:.4f} ({dd['std_per_degree'][d] / t[d]:.2f})"
                                   for _, dd in dcols[:-1]) + f" | {t[d]:.4f} |")
    a("")
    a("## 6. יציבות אימון")
    a("")
    tr = {s: res["training"][s] for s in seeds}
    tcols = [(f"3b-v2, זרע {s}", tr[s]) for s in seeds]
    if ref:
        tcols += [(f"3b, זרע {s}", ref["training"][s]) for s in ("0", "1")]
    a("| מדד | " + " | ".join(n for n, _ in tcols) + " |")
    a("|---|" + "---|" * len(tcols))

    def trow(label, fn):
        a(f"| {label} | " + " | ".join(fn(h) for _, h in tcols) + " |")

    trow("צעד המעבר", lambda h: str(h["switch_step"]))
    trow("ה־checkpoint שנבחר", lambda h: str(h["best_step"]))
    trow("שיעור clipping אחרי ה־warmup", lambda h: _pct(h["summary"]["clip_rate_after_warmup"])
         if h["summary"]["clip_rate_after_warmup"] is not None else "–")
    trow("נורמת גרדיאנט: חציון", lambda h: f"{h['summary']['median_grad_norm']:.3f}")
    trow("קפיצות: בחלון המעבר / מחוצה לו",
         lambda h: f"{len(h['summary']['spikes_transition'])} / {len(h['summary']['spikes_other'])}")
    trow("אחוזון 99 של הפסד לזוג, 100 הצעדים האחרונים", lambda h: _e(h["summary"]["p99_last_interval"]))

    def vbest(h):
        target = h["best_step"] or h["val"][-1]["step"]
        v = next(r for r in h["val"] if r["step"] == target)
        return " / ".join(_e(v[k]) for k in ("rec", "eq", "comp"))

    def vlast(h):
        v = h["val"][-1]
        return " / ".join(_e(v[k]) for k in ("rec", "eq", "comp"))

    trow("ולידציה ב־checkpoint: ‏L_rec / L_eq / L_comp", vbest)
    trow("ולידציה בסוף האימון: ‏L_rec / L_eq / L_comp", vlast)
    a("")
    a("## גרפים")
    a("")
    a("![עקומות ההפסד](train_curves.png)")
    a("")
    a("![יציבות הגרדיאנט](grad_stability.png)")
    a("")
    path.write_text("\n".join(L), encoding="utf-8")


# ---------- הכול ----------

def _load_ref_3b() -> tuple[dict | None, dict | None]:
    ref = diag = None
    p = RES_3B / "sanity_3b.json"
    if p.exists():
        j = json.loads(p.read_text(encoding="utf-8"))
        ref = {k: j[k] for k in ("chains", "control", "dashboard", "identifiability", "training")}
    q = RES_3B / "latent_functions_diag.json"
    if q.exists():
        diag = json.loads(q.read_text(encoding="utf-8"))
    return ref, diag


@torch.no_grad()
def write_all(out: Path, cfg, runs: dict, probes: dict, sweep: dict, test, norms, seconds: float) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    chains, dash, singles, preds, probe_res, readout = {}, {}, {}, {}, {}, {}
    for s, (model, _) in runs.items():
        s_ = str(s)
        zs = [model.encode(x) for x in test.xs]
        zk = [model.encode(x) for x in test.xk]
        chains[s_], preds[s_] = S3.chain_metrics_3b(zs, zk, test, model.decode)
        dash[s_] = S3.dashboard_3b(zs, test)
        singles[s_] = np.concatenate([SE._np(z) for z in zs])
        probe, ph = probes[s]
        pch, _ = S3.chain_metrics_3b(zs, zk, test, probe)
        probe_res[s_] = {**ph, "chains": pch}
    zs_p8 = [torch.tensor(c, dtype=torch.float32) for c in test.c9]
    chains["p8"], p8pred = S3.chain_metrics_3b(zs_p8, [torch.tensor(t, dtype=torch.float32) for t in test.truth],
                                               test, S3.analytic_decode)
    for k in range(1, 5):
        chains["p8"][k]["e_true"] = quant(sq_err(p8pred[k], test.truth[k - 1], tr_cov(test.truth[k - 1])))
    dash["truth"] = S3.dashboard_3b(zs_p8, test)
    ident = S3.identifiability(singles, preds, test)
    V64 = S3.V64
    for s_ in singles:
        align = S3.conj_np if ident["per_seed"][s_]["z2"]["use_conj"] else (lambda z: z)
        readout[s_] = {}
        for k in range(1, 5):
            x = SE._np(test.xk[k - 1])
            varx = float(x.var(0).mean())
            readout[s_][k] = {"z2": quant(((align(preds[s_][k]) @ V64.T - x) ** 2).mean(1) / varx)}
    latent_diag = DL.analyze({str(s): m for s, (m, _) in runs.items()}, out, "3b-v2")
    ref, diag3 = _load_ref_3b()
    gate1_t = None
    if SE.GATE1_JSON.exists():
        g = json.loads(SE.GATE1_JSON.read_text(encoding="utf-8"))
        gate1_t = {k: g["core"]["t"][k] for k in ("2", "3", "4")}
    res = {
        "meta": {"git_commit": _git("rev-parse", "HEAD"),
                 "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
                 "seeds": list(runs), "seconds": seconds, "pytest_summary": SE._pytest_summary(),
                 "spec": SPEC, "gate_thresholds": GATE,
                 "spectral_weights": M.spectral_weights().tolist(),
                 "norms": {"var_x": norms.var_x, "var_x12": norms.var_x12, "gamma": None},
                 "versions": {"python": platform.python_version(), "numpy": np.__version__,
                              "torch": torch.__version__}},
        "config": asdict(cfg), "sweep": sweep,
        "chains": chains, "dashboard": dash, "identifiability": ident, "analytic_readout": readout,
        "probe": probe_res, "latent_diag": latent_diag, "gate1_t": gate1_t,
        "ref_3b": ref, "latent_diag_3b": diag3,
        "training": {str(s): {k: v for k, v in h.items() if k != "step_log"} for s, (_, h) in runs.items()},
    }
    res["plots"] = SE.make_plots(runs, cfg, out)
    res["plots"].append(S3.plot_latent_vs_truth(singles, ident, np.concatenate(test.c9), out))
    res["plots"].append("latent_functions_diag.png")
    res_json = _jsonable(res)
    res_json["gate"] = evaluate_gate(res_json)
    (out / "sanity_3b_v2.json").write_text(json.dumps(res_json, ensure_ascii=False, indent=1), encoding="utf-8")
    write_report(res_json, out / "sanity_3b_v2_report.md")
    return res_json
