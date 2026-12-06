"""מחולל הדאטה של ספרינט 2: מפות חד־ממדיות חלקות על [-1,1] עם אמת אנליטית ידועה.

כל מפה היא פונקציה גולמית h(x; θ) של המשפחה, אחרי נרמול affine לטווח [-s, s]
לפי המינימום והמקסימום של h על הרשת הצפופה. לכן האמת מוגדרת במדויק, ואף מפה אינה על.

משפחות (תיקון 1: הזזות ופאזה שוברות את האי־זוגיות):
  A  tanh(a(x−b)), arctan(a(x−b))                  חד־חד ערכיות
  B  ((1+x+δ)/(2+δ))^γ                             חד־חד ערכיות
  C  sin(ωx+φ), Σ_{k=1..4} a_k T_k (לא מונוטוני)  לא חד־חד ערכיות
  D  (1/2a)·log(cosh(a(x−b+w)) / cosh(a(x−b−w)))  חד־חד ערכיות, כמעט שטוחות בקצוות

תיקון 2: דגימה מרובדת עם מספרים קבועים לכל משפחה, ודגימת דחייה על הזנב מעל דרגה 8
(ε₁) עם חסם ניסיונות לכל מפה.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np
from numpy.polynomial import chebyshev as C

N_DEG = 8
N_FULL = 1025                     # צמתי ההתמרה המלאה (דרגה 1024)
N_KEEP = 65                       # כמה מקדמים נשמרים לכל מפה
DENSE = np.cos(np.linspace(np.pi, 0.0, 4097))        # Chebyshev–Lobatto, בסדר עולה
TV_DENSE = C.chebvander(DENSE, N_KEEP - 1)           # [4097, 65]
UNIFORM64 = np.linspace(-1.0, 1.0, 64)
S_RANGE = (0.75, 0.90)

STRATA = {"A": 0.25, "B": 0.20, "C": 0.30, "D": 0.25}
SUBTYPES = {"A": ("tanh", "arctan"), "B": ("gamma",), "C": ("sine", "chebwave"),
            "D": ("softclip",)}
SUB_CODE = {"tanh": 0, "arctan": 1, "gamma": 2, "sine": 3, "chebwave": 4, "softclip": 5}
CODE_SUB = {v: k for k, v in SUB_CODE.items()}
PARAM_NAMES = {0: ("a", "b"), 1: ("a", "b"), 2: ("gamma", "delta"), 3: ("omega", "phi"),
               4: ("a1", "a2", "a3", "a4"), 5: ("a", "w", "b")}
_CHUNK = 2048


# ---------- התמרת צ'בישב על צמתים מהסוג הראשון ----------

def first_kind_nodes(n: int) -> np.ndarray:
    return np.cos((np.arange(n) + 0.5) * np.pi / n)


@lru_cache(maxsize=4)
def _transform_matrix(n: int) -> np.ndarray:
    theta = (np.arange(n) + 0.5) * np.pi / n
    return np.cos(np.outer(theta, np.arange(n)))


def cheb_coeffs_from_values(Y: np.ndarray, n_keep: int | None = None) -> np.ndarray:
    """Y: ערכים בצמתי first_kind_nodes(n), בציר האחרון -> מקדמי צ'בישב."""
    n = Y.shape[-1]
    V = _transform_matrix(n)[:, : (n if n_keep is None else n_keep)]
    c = (2.0 / n) * (Y @ V)
    c[..., 0] /= 2.0
    return c


def cheb_coeffs_from_fn(fn: Callable[[np.ndarray], np.ndarray], n: int = N_FULL,
                        n_keep: int | None = None) -> np.ndarray:
    return cheb_coeffs_from_values(fn(first_kind_nodes(n)), n_keep)


# ---------- הפונקציות הגולמיות ----------

def _logcosh(z: np.ndarray) -> np.ndarray:
    az = np.abs(z)
    return az + np.log1p(np.exp(-2.0 * az)) - np.log(2.0)


def _raw(code: int, th: np.ndarray, x: np.ndarray) -> np.ndarray:
    """th: [m, 5], x: [m, P] -> [m, P]."""
    p = [th[:, j:j + 1] for j in range(th.shape[1])]
    if code == 0:
        return np.tanh(p[0] * (x - p[1]))
    if code == 1:
        return np.arctan(p[0] * (x - p[1]))
    if code == 2:
        return ((1.0 + x + p[1]) / (2.0 + p[1])) ** p[0]
    if code == 3:
        return np.sin(p[0] * x + p[1])
    if code == 4:
        coefs = np.concatenate([np.zeros((th.shape[0], 1)), th[:, :4]], axis=1)
        return C.chebval(x, coefs.T[:, :, None], tensor=False)
    if code == 5:
        a, w, b = p[0], p[1], p[2]
        return (_logcosh(a * (x - b + w)) - _logcosh(a * (x - b - w))) / (2.0 * a)
    raise ValueError(f"unknown subtype code {code}")


def _sample_theta(code: int, m: int, rng: np.random.Generator) -> np.ndarray:
    th = np.zeros((m, 5))
    u = rng.uniform
    if code == 0:
        th[:, 0], th[:, 1] = u(0.5, 3.0, m), u(-0.5, 0.5, m)
    elif code == 1:
        th[:, 0], th[:, 1] = u(0.5, 4.0, m), u(-0.5, 0.5, m)
    elif code == 2:
        th[:, 0], th[:, 1] = np.exp(u(np.log(0.3), np.log(3.0), m)), u(0.1, 1.0, m)
    elif code == 3:
        th[:, 0], th[:, 1] = u(np.pi / 2, 5.0, m), u(-np.pi, np.pi, m)
    elif code == 4:
        th[:, :4] = rng.standard_normal((m, 4)) * 0.7 ** np.arange(1, 5)
    elif code == 5:
        th[:, 0], th[:, 1], th[:, 2] = u(1.5, 4.0, m), u(0.3, 0.8, m), u(-0.3, 0.3, m)
    return th


def _rho_est(coef: np.ndarray) -> np.ndarray:
    """הערכת ρ של אליפסת Bernstein מהשיפוע של log של מעטפת |c_k|."""
    a = np.abs(coef[:, 1:])
    env = np.maximum.accumulate(a[:, ::-1], axis=1)[:, ::-1]
    k = np.arange(1, coef.shape[1], dtype=float)[None, :]
    mask = env > 1e-13 * np.maximum(env[:, :1], 1e-300)
    y = np.log(np.maximum(env, 1e-300))
    n = mask.sum(1)
    sx, sy = (k * mask).sum(1), (y * mask).sum(1)
    sxx, sxy = (k * k * mask).sum(1), (k * y * mask).sum(1)
    den = n * sxx - sx ** 2
    slope = np.where(den > 0, (n * sxy - sx * sy) / np.where(den > 0, den, 1.0), -np.inf)
    rho = np.exp(-slope)
    return np.where(n >= 3, rho, np.inf)


def _build(code: int, th: np.ndarray, s: np.ndarray) -> dict[str, np.ndarray]:
    """כל התכונות של אצוות מועמדים מאותו תת־סוג."""
    out: dict[str, list] = {}
    nodes = first_kind_nodes(N_FULL)
    for i0 in range(0, th.shape[0], _CHUNK):
        t, sc = th[i0:i0 + _CHUNK], s[i0:i0 + _CHUNK, None]
        m = t.shape[0]
        raw_dense = _raw(code, t, np.broadcast_to(DENSE, (m, DENSE.size)))
        lo, hi = raw_dense.min(1, keepdims=True), raw_dense.max(1, keepdims=True)
        span = np.where(hi - lo > 1e-9, hi - lo, 1.0)

        def norm(raw):
            return sc * (2.0 * (raw - lo) / span - 1.0)

        dense = norm(raw_dense)
        coef_all = cheb_coeffs_from_values(norm(_raw(code, t, np.broadcast_to(nodes, (m, N_FULL)))))
        coef = coef_all[:, :N_KEEP]
        p8 = coef[:, :N_DEG + 1] @ TV_DENSE[:, :N_DEG + 1].T
        dvals = C.chebder(coef, axis=1) @ TV_DENSE[:, :N_KEEP - 1].T
        lip = np.abs(dvals).max(1)
        tol = 1e-8 * np.maximum(lip, 1e-300)
        k2 = np.arange(N_DEG + 1) ** 2
        chunk = {
            "lo": lo[:, 0], "hi": hi[:, 0], "valid": (hi - lo)[:, 0] > 1e-9,
            "coef": coef, "conv_tail": np.abs(coef_all[:, -32:]).max(1),
            "tail8": np.abs(dense - p8).max(1),
            "rho_est": _rho_est(coef),
            "injective": ~((dvals.min(1) < -tol) & (dvals.max(1) > tol)),
            "surjective": (dense.max(1) >= 1.0) & (dense.min(1) <= -1.0),
            "lip_true": lip, "lip_bound9": (k2 * np.abs(coef[:, :N_DEG + 1])).sum(1),
            "samples64": norm(_raw(code, t, np.broadcast_to(UNIFORM64, (m, UNIFORM64.size)))),
        }
        for key, val in chunk.items():
            out.setdefault(key, []).append(val)
    return {key: np.concatenate(v) for key, v in out.items()}


# ---------- בנק מפות ----------

@dataclass
class MapBank:
    family: np.ndarray
    subtype: np.ndarray
    code: np.ndarray
    theta: np.ndarray
    s: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    coef: np.ndarray          # [M, 65] מקדמי צ'בישב (התמרה של 1025 נקודות)
    conv_tail: np.ndarray     # max|c_k| ב־32 המקדמים האחרונים של ההתמרה המלאה
    tail8: np.ndarray         # sup|f − P_8 f| על הרשת הצפופה
    rho_est: np.ndarray
    injective: np.ndarray
    surjective: np.ndarray
    lip_true: np.ndarray      # max|f′| על הרשת הצפופה
    lip_bound9: np.ndarray    # Σ k²|c_k| של P_8 f
    samples64: np.ndarray     # קלט עתידי למקודד: 64 נקודות אחידות

    @property
    def c9(self) -> np.ndarray:
        return self.coef[:, :N_DEG + 1]

    def evaluate(self, idx: np.ndarray, x: np.ndarray) -> np.ndarray:
        """המפות idx[i] על x[i] (או על x משותף [P]). מחזיר [m, P]."""
        idx = np.asarray(idx)
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = np.broadcast_to(x, (idx.size, x.size))
        out = np.empty(x.shape)
        codes = self.code[idx]
        for code in np.unique(codes):
            m = codes == code
            rows = idx[m]
            raw = _raw(int(code), self.theta[rows], x[m])
            span = self.hi[rows] - self.lo[rows]
            out[m] = self.s[rows, None] * (2.0 * (raw - self.lo[rows, None]) / span[:, None] - 1.0)
        return out

    def params(self, i: int) -> dict[str, float]:
        names = PARAM_NAMES[int(self.code[i])]
        return {"subtype": str(self.subtype[i]), "s": float(self.s[i]),
                **{n: float(v) for n, v in zip(names, self.theta[i])}}


def _allocate(n: int, strata: dict[str, float]) -> dict[str, int]:
    fams = sorted(strata)
    exact = np.array([n * strata[f] for f in fams])
    counts = np.floor(exact).astype(int)
    order = np.argsort(-(exact - counts), kind="stable")
    counts[order[: n - counts.sum()]] += 1
    return dict(zip(fams, counts.tolist()))


def _fill(code: int, need: int, eps1: float, rng: np.random.Generator, max_tries: int,
          fam: str) -> tuple[dict[str, np.ndarray], int]:
    """דגימת דחייה: בכל סבב כל מקום ריק מקבל מועמד אחד; עד max_tries סבבים למקום."""
    parts, attempts, remaining = [], 0, need
    for _ in range(max_tries):
        th = _sample_theta(code, remaining, rng)
        s = rng.uniform(*S_RANGE, remaining)
        res = _build(code, th, s)
        ok = res["valid"] & (res["tail8"] <= eps1) & (res["conv_tail"] < 1e-13)
        if code == SUB_CODE["chebwave"]:
            ok &= ~res["injective"]
        attempts += remaining
        res.update(theta=th, s=s)
        parts.append({k: v[ok] for k, v in res.items()})
        remaining -= int(ok.sum())
        if remaining == 0:
            break
    else:
        raise RuntimeError(
            f"rejection cap of {max_tries} tries per map reached for family {fam} "
            f"({CODE_SUB[code]}) at eps1={eps1:g}: {remaining} of {need} maps unfilled")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, attempts


def make_bank(n_maps: int, eps1: float = 1e-3, seed: int = 0,
              strata: dict[str, float] = STRATA, max_tries: int = 200) -> tuple[MapBank, dict]:
    rng = np.random.default_rng(seed)
    counts = _allocate(n_maps, strata)
    cols: dict[str, list] = {}
    stats: dict = {}
    for fam in sorted(counts):
        subs = SUBTYPES[fam]
        slot_sub = rng.integers(len(subs), size=counts[fam])
        fam_stats = {"needed": counts[fam], "attempts": 0, "accepted": 0, "by_subtype": {}}
        for si, sub in enumerate(subs):
            need = int(np.sum(slot_sub == si))
            if need == 0:
                continue
            code = SUB_CODE[sub]
            res, att = _fill(code, need, eps1, rng, max_tries, fam)
            res["family"] = np.full(need, fam)
            res["subtype"] = np.full(need, sub)
            res["code"] = np.full(need, code)
            for k, v in res.items():
                cols.setdefault(k, []).append(v)
            fam_stats["attempts"] += att
            fam_stats["accepted"] += need
            fam_stats["by_subtype"][sub] = {"accepted": need, "attempts": att,
                                            "rejection_rate": 1.0 - need / att}
        fam_stats["rejection_rate"] = (1.0 - fam_stats["accepted"] / fam_stats["attempts"]
                                       if fam_stats["attempts"] else 0.0)
        stats[fam] = fam_stats
    data = {k: np.concatenate(v) for k, v in cols.items()}
    fields = MapBank.__dataclass_fields__
    return MapBank(**{k: data[k] for k in fields}), stats


def make_chains(n_chains: int, k_max: int = 4, eps1: float = 1e-3, seed: int = 0,
                max_tries: int = 200) -> tuple[MapBank, np.ndarray, dict]:
    """שרשראות בסדר זמן: chain_idx[c, t] היא המפה שמופעלת בצעד t+1."""
    bank, stats = make_bank(n_chains * k_max, eps1=eps1, seed=seed, max_tries=max_tries)
    perm = np.random.default_rng([seed, 1]).permutation(n_chains * k_max)
    return bank, perm.reshape(n_chains, k_max), stats
