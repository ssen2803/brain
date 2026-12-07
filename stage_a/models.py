"""רכיבי ספרינטים 3a ו־3b: מקודד, הטלה רדיאלית חלקה, מפענח אנליטי, מפענח נלמד ומקודד LSQ (אורקל).

חוזה:
- ההטלה מופעלת רק על פלט המקודד (`Sanity3a.encode`), ולעולם לא על פלט C (`Sanity3a.compose`).
- המפענח האנליטי: D(z)(t_j) = Σ c_k T_k(t_j) על 64 הנקודות האחידות, בלי פרמטרים.
- המפענח הנלמד (3b): MLP קטן, בלי skip ובלי שום מטריצה אנליטית.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from numpy.polynomial import chebyshev as C
from torch import Tensor, nn

from stage_a import cheb_engine as E
from stage_a import data_gen as G

N = 8
R_MAX = 0.98
P_CLAMP = 8.0
N_SUP_GRID = 257
DEC_WIDTH = 128


class SmoothRadialClamp(nn.Module):
    """הטלה רדיאלית חלקה: r_out = r / (1 + (r/r_max)^p)^(1/p), ‏z_out = z · r_out / r.

    r הוא max|f| על רשת Chebyshev–Lobatto של 257 נקודות. עבור דרגה 8, זה נמוך
    מה־sup האמיתי לכל היותר ב־0.12%. הנוסחה היא ה־soft-min הסטנדרטי של r ו־r_max.
    """

    def __init__(self, r_max: float = R_MAX, p: float = P_CLAMP, n_grid: int = N_SUP_GRID,
                 n_deg: int = N):
        super().__init__()
        self.r_max, self.p = r_max, p
        grid = np.cos(np.linspace(0.0, np.pi, n_grid))
        self.register_buffer("V", torch.tensor(C.chebvander(grid, n_deg), dtype=torch.float32))

    def radius(self, z: Tensor) -> Tensor:
        return (z @ self.V.to(z.dtype).T).abs().amax(-1)

    def forward(self, z: Tensor) -> Tensor:
        r = self.radius(z).clamp_min(1e-30)
        log_scale = -F.softplus(self.p * torch.log(r / self.r_max)) / self.p
        return z * torch.exp(log_scale).unsqueeze(-1)


class AnalyticDecoder(nn.Module):
    def __init__(self, grid: np.ndarray = G.UNIFORM64, n_deg: int = N):
        super().__init__()
        self.register_buffer("V", torch.tensor(C.chebvander(grid, n_deg), dtype=torch.float32))

    def forward(self, z: Tensor) -> Tensor:
        return z @ self.V.to(z.dtype).T


class LsqEncoder(nn.Module):
    """אורקל: התאמת ריבועים פחותים של פולינום מדרגה N ל־64 הדגימות."""

    def __init__(self, grid: np.ndarray = G.UNIFORM64, n_deg: int = N):
        super().__init__()
        pinv = np.linalg.pinv(C.chebvander(grid, n_deg))         # [N+1, 64]
        self.register_buffer("P", torch.tensor(pinv, dtype=torch.float64))

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.P.to(x.dtype).T


class Encoder(nn.Module):
    def __init__(self, n_in: int = 64, width: int = 256, n_out: int = N + 1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, n_out))

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class Sanity3a(nn.Module):
    def __init__(self, width: int = 256):
        super().__init__()
        self.encoder = Encoder(width=width)
        self.clamp = SmoothRadialClamp()
        self.decoder = AnalyticDecoder()

    def encode(self, x: Tensor) -> Tensor:
        return self.clamp(self.encoder(x))

    @staticmethod
    def compose(z_outer: Tensor, z_inner: Tensor) -> Tensor:
        return E.compose(z_outer, z_inner)

    def decode(self, z: Tensor) -> Tensor:
        return self.decoder(z)


class LearnedDecoder(nn.Module):
    """MLP ‏[B, N+1] → [B, 64] עם `depth` שכבות נסתרות ברוחב `width` ו־SiLU."""

    def __init__(self, n_in: int = N + 1, width: int = DEC_WIDTH, depth: int = 2, n_out: int = 64):
        super().__init__()
        layers, d = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, z: Tensor) -> Tensor:
        return self.net(z)


class Sanity3b(Sanity3a):
    """כמו Sanity3a, עם מפענח נלמד. המקודד נבנה ראשון, ולכן האתחול שלו זהה ל־3a באותו זרע."""

    def __init__(self, width: int = 256, dec_width: int = DEC_WIDTH):
        super().__init__(width)
        self.decoder = LearnedDecoder(width=dec_width)


SPECTRAL_K0 = 2.0


def spectral_weights(n_deg: int = N, k0: float = SPECTRAL_K0) -> Tensor:
    """w_k = 1 / (1 + (k/k0)²), ל־k = 0..N. קבוע, לא תלוי בדאטה."""
    k = torch.arange(n_deg + 1, dtype=torch.float32)
    return 1.0 / (1.0 + (k / k0) ** 2)


class Sanity3bV2(Sanity3b):
    """3b עם התניה ספקטרלית קבועה על הפלט הגולמי של המקודד, לפני ההטלה."""

    def __init__(self, width: int = 256, dec_width: int = DEC_WIDTH):
        super().__init__(width, dec_width)
        self.register_buffer("w_spec", spectral_weights())

    def encode(self, x: Tensor) -> Tensor:
        return self.clamp(self.encoder(x) * self.w_spec.to(x.dtype))
