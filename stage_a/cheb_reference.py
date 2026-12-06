"""ייחוסים מדויקים ב־FP64, במסלול קוד בלתי תלוי במנוע (numpy.polynomial בלבד).

- ref_compose_full: אינטרפולציה מלאה של f∘g ב־N²+1 נקודות (65 עבור N=8), ואז קיטוע.
- ref_chain_projection: הטלה מדויקת של P_N(ak∘…∘a1) ב־n_points(N, N^k) צמתים
  (261 עבור k=3, ‏2053 עבור k=4), עם הערכה מקוננת של numpy chebval. עובד ב־batch.
- ref_chain_full: אינטרפולציה מלאה של השרשרת ב־N^k+1 נקודות. משמש רק לבדיקה 8.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial import chebyshev as C

from stage_a.cheb_engine import n_points


def ref_compose_full(f: np.ndarray, g: np.ndarray) -> np.ndarray:
    N = len(f) - 1
    full = C.chebinterpolate(lambda t: C.chebval(C.chebval(t, g), f), N * N)
    return full[: N + 1]


def ref_chain_projection(maps: np.ndarray, n: int | None = None) -> np.ndarray:
    """maps: [..., k, N+1] בסדר זמן -> [..., N+1]."""
    maps = np.asarray(maps, dtype=np.float64)
    k, N = maps.shape[-2], maps.shape[-1] - 1
    n = n_points(N, N ** k) if n is None else n
    x = C.chebpts1(n)
    Tv = C.chebvander(x, N)                                   # [n, N+1]
    batch = maps.shape[:-2]
    y = np.broadcast_to(x, batch + (n,)).copy()
    for t in range(k):
        coef = np.moveaxis(maps[..., t, :], -1, 0)[..., None]   # [N+1, ..., 1]
        y = C.chebval(y, coef, tensor=False)
    out = (2.0 / n) * (y @ Tv)
    out[..., 0] /= 2.0
    return out


def ref_chain_full(maps: list[np.ndarray]) -> np.ndarray:
    N = len(maps[0]) - 1

    def chain(t):
        y = t
        for a in maps:
            y = C.chebval(y, a)
        return y

    return C.chebinterpolate(chain, N ** len(maps))[: N + 1]
