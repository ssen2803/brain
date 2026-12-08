"""שלב 1א׳: מדד שימור סוג הפונקציה ופירוק השגיאה לפי משפחה.

המפרט: docs/specs/2026-12-08-stage-1a-spectral-fidelity.md, סעיף 4. הכל דטרמיניסטי, על 64 הנקודות.

- נקודות קיצון פנימיות: חילופי סימן ברצף sign(dy_i) על הצעדים שבהם |dy_i| > eps_slope.
- מונוטונית ⇔ אפס נקודות קיצון. שימור סוג ⇔ אותו מספר קיצון ב־y וב־ŷ.
- יחס אמפליטודה: ptp(ŷ) / ptp(y).
"""
from __future__ import annotations

import numpy as np

EPS_SLOPE = 1e-3
EPS_LADDER = (1e-3, 3e-3, 1e-2)
FAMILIES = ("A", "B", "C", "D")


def extrema_count(y: np.ndarray, eps: float = EPS_SLOPE) -> np.ndarray:
    """y: [..., P] → מספר נקודות הקיצון הפנימיות לכל שורה."""
    dy = np.diff(np.asarray(y, dtype=np.float64), axis=-1)
    s = np.where(np.abs(dy) > eps, np.sign(dy), 0.0)
    prev = np.zeros(s.shape[:-1])
    count = np.zeros(s.shape[:-1], dtype=np.int64)
    for i in range(s.shape[-1]):
        cur = s[..., i]
        count += ((cur != 0) & (prev != 0) & (cur != prev)).astype(np.int64)
        prev = np.where(cur != 0, cur, prev)
    return count


def amplitude_ratio(y_hat: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.ptp(np.asarray(y_hat, dtype=np.float64), axis=-1) / np.ptp(np.asarray(y, dtype=np.float64), axis=-1)


def type_stats(y: np.ndarray, y_hat: np.ndarray, eps: float = EPS_SLOPE) -> dict[str, np.ndarray]:
    n_true, n_hat = extrema_count(y, eps), extrema_count(y_hat, eps)
    return {"n_ext_true": n_true, "n_ext_hat": n_hat, "preserved": n_true == n_hat,
            "amp_ratio": amplitude_ratio(y_hat, y)}


def summarize_type(ts: dict[str, np.ndarray], groups: dict[str, np.ndarray]) -> dict:
    """לכל קבוצה: שיעור שימור הסוג, שיעור המונוטוניות שנשמרה, שיעור הקיצון שנשמר וחציון האמפליטודה."""
    out = {}
    for g, mask in groups.items():
        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            out[g] = {"n": 0}
            continue
        mono, fold = mask & (ts["n_ext_true"] == 0), mask & (ts["n_ext_true"] > 0)
        out[g] = {"n": int(mask.sum()),
                  "type_preserved": float(ts["preserved"][mask].mean()),
                  "monotone_kept": float(ts["preserved"][mono].mean()) if mono.any() else None,
                  "extrema_preserved": float(ts["preserved"][fold].mean()) if fold.any() else None,
                  "n_folding": int(fold.sum()),
                  "amp_ratio_p50": float(np.median(ts["amp_ratio"][mask])),
                  "n_ext_true_p50": float(np.median(ts["n_ext_true"][mask])),
                  "n_ext_hat_p50": float(np.median(ts["n_ext_hat"][mask]))}
    return out


def chain_groups(fams: np.ndarray, k: int) -> dict[str, np.ndarray]:
    """fams: [T, n] תוויות משפחה לפי מיקום בשרשרת. ‏k = 1: לפי משפחה; ‏k ≥ 2: עם C מול מונוטוניות בלבד."""
    fams = np.asarray(fams)
    if k == 1:
        return {f: fams[0] == f for f in FAMILIES}
    has_c = (fams[:k] == "C").any(0)
    groups = {"with_C": has_c, "monotone_only": ~has_c}
    if k == 2:
        groups.update({f"{f}o{f}": (fams[0] == f) & (fams[1] == f) for f in FAMILIES})
    return groups


def group_quantiles(err: np.ndarray, groups: dict[str, np.ndarray]) -> dict:
    out = {}
    for g, mask in groups.items():
        v = np.asarray(err, dtype=np.float64)[np.asarray(mask, dtype=bool)]
        out[g] = ({"n": int(len(v)), "p50": float(np.median(v)), "p90": float(np.quantile(v, 0.9)),
                   "mean": float(v.mean())} if len(v) else {"n": 0})
    return out


def calibrate_eps(y: np.ndarray, y_truth: np.ndarray, need: float = 0.99) -> dict:
    """הכיול שבמפרט: ה־eps הקטן ביותר בסולם שבו הקריאה של האמת שומרת על הסוג ב־≥ need מהמפות."""
    rates = {}
    for eps in EPS_LADDER:
        rates[eps] = float(type_stats(y, y_truth, eps)["preserved"].mean())
        if rates[eps] >= need:
            return {"eps": eps, "rates": rates, "passed": True}
    return {"eps": EPS_LADDER[-1], "rates": rates, "passed": False}
