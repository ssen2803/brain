"""שלב 1א׳: עוגני הזהות (`L_id`), זנב ההרכבה (`L_tail`) והנגזרת הדיסקרטית (`L_H1`).

המפרט: docs/specs/2026-12-08-stage-1a-spectral-fidelity.md, סעיף 3.

- `L_id`: שני עוגנים אי־זוגיים. ‏`s0 = 0.85·t` סוגר retract, הזזה ודיפאומורפיזמים לא ליניאריים,
  אבל מתחלף עם כל מתיחה. ‏`s1 = 0.85·t − 0.25·t³` קובע גם את הסקאלה. ‏Z₂ לא משנה אף אחד מהם.
- `L_tail`: האנרגיה של f∘g מעל דרגה 8, על n צמתים מהסוג הראשון. עם n = 65 (deg(f∘g) ≤ 64)
  הממוצע שווה בדיוק ל־Σ_{m≥9} c_m²/2. עם n = 37, ‏T_37 ≡ 0 ו־T_m, T_{74−m} מתאבכים בסימן הפוך.
- `slope_loss`: ‏mean((dy − dŷ)²) / sg(mean(dy²)) על 64 הנקודות האחידות.

שלב 1a-v2 (docs/specs/2026-12-08-stage-1a-v2.md, סעיף 3):
- `high_pass_loss`: ‏mean_rows Σ_{k=6,7,8} k²·z_k² על הקוד אחרי ה־clamp. הגרדיאנט לפי z הוא אפס בדיוק ב־k = 0..5.
- `schedule_v2`: ‏w (ה־ramp הקיים של L_eq ו־L_comp) ו־γ_eff של H1, כפונקציה של מספר הצעד.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from stage_a import cheb_engine as E
from stage_a import data_gen as G
from stage_a import models as M

ANCHOR_NAMES = ("s0", "s1")
# הדגימה של כל עוגן כפולינום ב־t, והקוד המדויק שלו בבסיס צ'בישב (t³ = (3T_1 + T_3)/4)
ANCHOR_TARGETS = {"s0": {1: 0.85}, "s1": {1: 0.85 - 0.25 * 0.75, 3: -0.25 * 0.25}}
TAIL_NODES = 65
K_HIGH = (6, 7, 8)


def anchor_samples(dtype=torch.float32, device=None) -> Tensor:
    t = torch.tensor(G.UNIFORM64, dtype=torch.float64)
    xs = torch.stack([0.85 * t, 0.85 * t - 0.25 * t ** 3])
    return xs.to(dtype=dtype, device=device)


def anchor_targets(dtype=torch.float32, device=None) -> Tensor:
    z = torch.zeros(len(ANCHOR_NAMES), M.N + 1, dtype=torch.float64)
    for i, name in enumerate(ANCHOR_NAMES):
        for k, v in ANCHOR_TARGETS[name].items():
            z[i, k] = v
    return z.to(dtype=dtype, device=device)


def identity_anchor_loss(z_anchor: Tensor, target: Tensor) -> Tensor:
    """‏L_id = Σ_s ‖E(x_s) − z_s‖², סכום על 9 המקדמים ועל שני העוגנים."""
    return ((z_anchor - target) ** 2).sum()


def tail_from_values(F: Tensor, n: int, n_deg: int = M.N) -> Tensor:
    """F: ערכים ב־n הצמתים מהסוג הראשון, בציר האחרון. מחזיר mean_j (F − P_N F)² לכל שורה."""
    _, V = E.nodes(n, n_deg, F.dtype, F.device)
    h = (F @ V) * E._proj_weights(n, n_deg, F.dtype, F.device)
    return ((F - h @ V.T) ** 2).mean(-1)


def composition_tail(z_outer: Tensor, z_inner: Tensor, n_nodes: int = TAIL_NODES) -> Tensor:
    """זנב f∘g מעל דרגה N לכל זוג: [..., N+1] × [..., N+1] → [...]."""
    E._check_pair(z_outer, z_inner)
    n_deg = z_outer.shape[-1] - 1
    _, V = E.nodes(n_nodes, n_deg, z_inner.dtype, z_inner.device)
    F = E.evaluate(z_outer, z_inner @ V.T)
    return tail_from_values(F, n_nodes, n_deg)


def composition_tail_loss(z_outer: Tensor, z_inner: Tensor, n_nodes: int = TAIL_NODES) -> Tensor:
    """ממוצע לא מנורמל על ה־batch."""
    return composition_tail(z_outer, z_inner, n_nodes).mean()


def slope_loss(y_hat: Tensor, y: Tensor, eps: float = 1e-8) -> Tensor:
    dy = y[..., 1:] - y[..., :-1]
    dy_hat = y_hat[..., 1:] - y_hat[..., :-1]
    return ((dy - dy_hat) ** 2).mean() / ((dy ** 2).mean().detach() + eps)


def clamp_preimage(z_out: Tensor, r_max: float = M.R_MAX, p: float = M.P_CLAMP,
                   n_grid: int = M.N_SUP_GRID) -> tuple[Tensor, float, float]:
    """המקור של z_out בהטלה הרדיאלית: מחזיר (z_pre, r, dr_out/dr). נכשל אם z_out מחוץ ל־r_max."""
    grid = np.cos(np.linspace(0.0, np.pi, n_grid))
    V = torch.tensor(np.polynomial.chebyshev.chebvander(grid, z_out.shape[-1] - 1), dtype=z_out.dtype)
    r_out = float((z_out @ V.T).abs().amax())
    if not r_out < r_max:
        raise ValueError(f"target radius {r_out} is not below r_max {r_max}")
    r = r_out / (1.0 - (r_out / r_max) ** p) ** (1.0 / p)
    deriv = (1.0 + (r / r_max) ** p) ** (-1.0 - 1.0 / p)
    return z_out * (r / r_out), r, deriv


# ---------- שלב 1a-v2 ----------

def high_pass_loss(z: Tensor) -> Tensor:
    """‏L_hp = mean over rows of Σ_{k=6,7,8} k²·z_k². z: [..., N+1], הקוד אחרי ה־clamp."""
    k = torch.tensor(K_HIGH, dtype=z.dtype, device=z.device)
    return (k ** 2 * z[..., K_HIGH[0]:K_HIGH[-1] + 1] ** 2).sum(-1).mean()


def schedule_v2(step: int, warmup: int = 500, ramp: int = 1500, h1_start: int = 1000, h1_end: int = 3000,
                gamma: float = 0.3) -> dict:
    """המשקלים בצעד `step` (מ־0). ‏w זהה לנוסחה של `train_sanity.train_one` עם warmup קבוע."""
    w = 0.0 if step < warmup else min(1.0, (step - warmup + 1) / ramp)
    g = gamma * min(1.0, max(0.0, (step - h1_start) / (h1_end - h1_start)))
    return {"w": w, "gamma_h1": g}
