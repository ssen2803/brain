"""שלב 1א׳: תוויות המשפחה של הולידציה ושל סט המבחן, משוחזרות מאותו בנק ונבדקות מול הדאטה השמור.

הבנק דטרמיניסטי בזרע, ולכן `make_chains` עם אותם פרמטרים מחזיר את אותן מפות בדיוק.
הבדיקה משווה את הדגימות לקבצים של ספרינט 4 (`pairs.npz`, ‏`test.npz`) לפני שמשתמשים בתוויות.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from stage_a import data_gen as G

VAL = {"n": 2000, "k_max": 2, "seed": 200}
TEST4 = {"n": 2000, "k_max": 6, "seed": 300}


def bank_labels(n: int, k_max: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """→ (fams [k_max, n], samples [k_max, n, 64])."""
    bank, idx, _ = G.make_chains(n, k_max=k_max, eps1=1e-3, seed=seed)
    fams = np.stack([np.asarray(bank.family)[idx[:, t]] for t in range(k_max)])
    xs = np.stack([bank.samples64[idx[:, t]] for t in range(k_max)])
    return fams.astype("<U1"), xs


def check_against(xs: np.ndarray, stored: list[np.ndarray]) -> float:
    """הפרש מקסימלי בין הדגימות המשוחזרות (מוטלות ל־float32) לבין השמורות."""
    return max(float(np.abs(xs[t].astype(np.float32) - s).max()) for t, s in enumerate(stored))


def load_labels(sprint4_data: Path, cache: Path) -> dict:
    """מחזיר {"val": [2, n], "test": [6, n]} ומאמת מול הדאטה של ספרינט 4. נשמר במטמון."""
    if cache.exists():
        d = np.load(cache)
        return {"val": d["val"], "test": d["test"]}
    pairs, test = np.load(sprint4_data / "pairs.npz"), np.load(sprint4_data / "test.npz")
    fv, xv = bank_labels(**VAL)
    dv = check_against(xv, [pairs["val_x1"], pairs["val_x2"]])
    ft, xt = bank_labels(**TEST4)
    dt = check_against(xt, list(test["xs"]))
    if dv != 0.0 or dt != 0.0:
        raise RuntimeError(f"regenerated banks do not match the stored data: val {dv}, test {dt}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, val=fv, test=ft)
    return {"val": fv, "test": ft}
