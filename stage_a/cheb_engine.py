"""מנוע ההרכבה המדויק של צ'בישב (ספרינט 1).

חוזה:
- מקדמים בציר האחרון, `[..., N+1]`; כל הצירים המובילים עוברים broadcast.
- `compose(f, g)` = P_N(f∘g): קודם g, אחר כך f.
- `rollout([a1..ak])` = ak∘…∘a1, מחושב כ־acc = compose(a_t, acc).
- `carleman(g)[:, j]` = P_N(T_j∘g), ולכן carleman(g) @ f = compose(f, g)
  ו־K(g∘h) = K(h) @ K(g) (מדויק כש־g אפינית).

השיטה: דגימה ב־n צמתי צ'בישב מהסוג הראשון, Clenshaw ללא arccos,
והטלה בדידה. עם n = n_points(N, N²) ההטלה מדויקת: אין aliasing לתוך 9 המקדמים.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np
import torch
from torch import Tensor


def n_points(N: int, D: int) -> int:
    """מספר הצמתים המינימלי שמחזיר במדויק את N+1 המקדמים של פולינום מדרגה D."""
    return (D + N) // 2 + 1


@lru_cache(maxsize=None)
def _nodes_np(n: int, N: int) -> tuple[np.ndarray, np.ndarray]:
    theta = (np.arange(n) + 0.5) * np.pi / n
    return np.cos(theta), np.cos(np.outer(theta, np.arange(N + 1)))


_NODE_CACHE: dict = {}


def nodes(n: int, N: int, dtype=torch.float64, device=None) -> tuple[Tensor, Tensor]:
    """צמתים x[n] ומטריצה V[n, N+1] = T_k(x_i), מחושבים ב־FP64 ומומרים ל־dtype.

    התוצאה נשמרת במטמון לפי (n, N, dtype, device), כדי שעל GPU לא תהיה העתקה מהמארח בכל
    קריאה ל־compose. הטנזורים המוחזרים משותפים: אסור לשנות אותם במקום.
    """
    dev = torch.device(device) if device is not None else torch.device("cpu")
    key = (n, N, dtype, dev)
    hit = _NODE_CACHE.get(key)
    if hit is None:
        x, V = _nodes_np(n, N)
        hit = (torch.tensor(x, dtype=dtype, device=dev), torch.tensor(V, dtype=dtype, device=dev))
        _NODE_CACHE[key] = hit
    return hit


def _proj_weights(n: int, N: int, dtype, device) -> Tensor:
    key = ("w", n, N, dtype, torch.device(device))
    hit = _NODE_CACHE.get(key)
    if hit is None:
        hit = torch.full((N + 1,), 2.0 / n, dtype=dtype, device=device)
        hit[0] = 1.0 / n
        _NODE_CACHE[key] = hit
    return hit


def _check_pair(f: Tensor, g: Tensor) -> None:
    if f.dtype != g.dtype:
        raise ValueError(f"dtype mismatch: f is {f.dtype}, g is {g.dtype}")
    if f.shape[-1] != g.shape[-1]:
        raise ValueError(f"degree mismatch: f has {f.shape[-1]} coefficients, g has {g.shape[-1]}")


def evaluate(f: Tensor, x: Tensor) -> Tensor:
    """הערכת Σ f_k T_k(x) בלולאת Clenshaw. f: [..., N+1], x: [..., M] -> [..., M]."""
    if f.dtype != x.dtype:
        raise ValueError(f"dtype mismatch: f is {f.dtype}, x is {x.dtype}")
    N = f.shape[-1] - 1
    shape = torch.broadcast_shapes(f.shape[:-1] + (1,), x.shape)
    b1 = torch.zeros(shape, dtype=x.dtype, device=x.device)
    b2 = torch.zeros_like(b1)
    for k in range(N, 0, -1):
        b1, b2 = f[..., k:k + 1] + 2.0 * x * b1 - b2, b1
    return f[..., 0:1] + x * b1 - b2


def compose(f: Tensor, g: Tensor, n: int | None = None) -> Tensor:
    """P_N(f∘g) בהטלה מדויקת. n מאפשר לבדוק מה קורה עם פחות צמתים."""
    _check_pair(f, g)
    N = f.shape[-1] - 1
    n = n_points(N, N * N) if n is None else n
    if n <= N:
        raise ValueError(f"need more than N={N} nodes, got n={n}")
    _, V = nodes(n, N, g.dtype, g.device)
    G = g @ V.T                                   # g בצמתים: [..., n]
    F = evaluate(f, G)                            # f(g(x_i)): [..., n]
    return (F @ V) * _proj_weights(n, N, g.dtype, g.device)


def _as_list(maps: Sequence[Tensor] | Tensor) -> list[Tensor]:
    seq = list(maps.unbind(-2)) if isinstance(maps, Tensor) else list(maps)
    if not seq:
        raise ValueError("empty chain")
    return seq


def rollout(maps: Sequence[Tensor] | Tensor) -> Tensor:
    """שרשרת בסדר זמן: [a1..ak] -> ak∘…∘a1. טנזור מתקבל כ־[..., k, N+1]."""
    seq = _as_list(maps)
    acc = seq[0]
    for a in seq[1:]:
        acc = compose(a, acc)
    return acc


def carleman(g: Tensor) -> Tensor:
    """K_g: [..., N+1, N+1] עם עמודה j = P_N(T_j∘g)."""
    N = g.shape[-1] - 1
    basis = torch.eye(N + 1, dtype=g.dtype, device=g.device)    # שורה j = T_j
    cols = compose(basis, g.unsqueeze(-2))                        # [..., j, coef]
    return cols.transpose(-1, -2)


def all_bracketings(maps: Sequence[Tensor] | Tensor) -> list[tuple[str, Tensor]]:
    """כל עצי הסוגריים של ak∘…∘a1 (Catalan(k−1) עצים), בסדר דטרמיניסטי."""
    seq = _as_list(maps)
    k = len(seq)
    fn = seq[::-1]                                # כתיב פונקציות: החיצונית ראשונה
    names = [f"a{k - i}" for i in range(k)]

    def trees(i: int, j: int) -> list[tuple[str, Tensor]]:
        if j - i == 1:
            return [(names[i], fn[i])]
        out = []
        for s in range(i + 1, j):
            for ln, lv in trees(i, s):
                for rn, rv in trees(s, j):
                    out.append((f"({ln}∘{rn})", compose(lv, rv)))
        return out

    return trees(0, k)


def conj_z2(c: Tensor) -> Tensor:
    """הצמדה ב־s(x) = −x: f ↦ s∘f∘s, כלומר c_k ↦ (−1)^(k+1)·c_k."""
    k = torch.arange(c.shape[-1], device=c.device)
    sign = torch.where(k % 2 == 0, -1.0, 1.0).to(c.dtype)
    return c * sign


def conj_affine(c: Tensor, a, b) -> Tensor:
    """הצמדה אפינית: f ↦ φ∘f∘φ⁻¹ עם φ(x) = a·x + b.

    מדויקת: הארגומנט הפנימי של הקומפוזיציה הראשונה אפיני, והחיצוני של השנייה אפיני.
    המקרה a = −1, b = 0 הוא conj_z2. a ו־b יכולים להיות טנזורים עם גרדיאנט.
    """
    a = torch.as_tensor(a, dtype=c.dtype, device=c.device)
    b = torch.as_tensor(b, dtype=c.dtype, device=c.device)
    shape = c.shape[:-1] + (1,)
    a_, b_ = a.expand(shape), b.expand(shape)
    rest = c.new_zeros(c.shape[:-1] + (c.shape[-1] - 2,))
    phi = torch.cat([b_, a_, rest], -1)
    phi_inv = torch.cat([-b_ / a_, 1.0 / a_, rest], -1)
    return compose(phi, compose(c, phi_inv))
