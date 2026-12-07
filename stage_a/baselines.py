"""ספרינט 4: ארבע אלגברות לטנטיות להשוואה מבוקרת.

לכל ארבעת המודלים אותו ממשק (`encode`, `compose`, `decode`, `reg`), אותו ממד לטנט (9),
אותו מקודד (64→256→256→9) ואותו מפענח נלמד (9→128→128→64). המקודד נבנה ראשון והמפענח
שני, ולכן באותו זרע האתחול שלהם זהה בכל ארבעת המודלים (זרעים מזווגים).

ההטלה מופעלת רק על פלט המקודד, לעולם לא על פלט ההרכבה.
כיוון ההרכבה זהה בכולם: `compose(z_outer, z_inner)` מייצג את outer∘inner.

- cheb:       מנוע 37 הנקודות הקפוא, התניה ספקטרלית w_k, הטלת sup חלקה (3b-v2 בדיוק).
- matrix:     הלטנט הוא מטריצה 3×3, ההרכבה M_outer @ M_inner, חסם Schatten-8 חלק.
- latent_mlp: מרכיב נלמד 18→64→64→9, חסם L2 חלק על פלט המקודד.
- additive:   z_outer + z_inner (קומוטטיבי), אותו חסם L2 חלק.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from stage_a import models as M

LATENT = M.N + 1                 # 9
R_MAX = M.R_MAX                  # 0.98
MLP_WIDTH = 64
EPS = 1e-12
NAMES = ("cheb", "matrix", "latent_mlp", "additive")
LABELS = {"cheb": "Chebyshev", "matrix": "Matrix 3x3", "latent_mlp": "Latent-MLP", "additive": "Additive"}


def smooth_scale(r: Tensor, r_max: float = R_MAX) -> Tensor:
    """1 / (1 + (r/r_max)^8)^(1/8): ה־soft-min של r ו־r_max, מחולק ב־r."""
    return 1.0 / (1.0 + (r / r_max) ** 8) ** 0.125


class SchattenClamp(nn.Module):
    """חסם חלק על נורמת Schatten-8 של מטריצה [..., 3, 3].

    ‖M‖_S8 = (tr (MᵀM)^4)^(1/8) ≥ σ_max(M), ואחרי ההטלה ‖M_out‖_S8 < r_max, ולכן σ_max(M_out) < r_max.
    בלי SVD: הנגזרת מוגדרת בכל נקודה, כולל ערכים סינגולריים חוזרים (M = I) ו־M = 0.
    """

    def __init__(self, r_max: float = R_MAX):
        super().__init__()
        self.r_max = r_max

    @staticmethod
    def radius(Mx: Tensor) -> Tensor:
        G = Mx.transpose(-1, -2) @ Mx
        G2 = G @ G
        G4 = G2 @ G2
        return (G4.diagonal(dim1=-2, dim2=-1).sum(dim=-1) + EPS) ** 0.125

    def forward(self, Mx: Tensor) -> Tensor:
        return Mx * smooth_scale(self.radius(Mx), self.r_max).unsqueeze(-1).unsqueeze(-1)


class L2Clamp(nn.Module):
    """אותו soft-min, על נורמת L2 של וקטור הלטנט."""

    def __init__(self, r_max: float = R_MAX):
        super().__init__()
        self.r_max = r_max

    @staticmethod
    def radius(z: Tensor) -> Tensor:
        return (z.pow(2).sum(-1) + EPS).sqrt()

    def forward(self, z: Tensor) -> Tensor:
        return z * smooth_scale(self.radius(z), self.r_max).unsqueeze(-1)


class ChebModel(M.Sanity3bV2):
    """3b-v2 ללא שינוי: מקודד → ·w_k → הטלת sup חלקה; הרכבה במנוע 37 הנקודות; מפענח נלמד."""
    name = "cheb"

    def reg(self, z: Tensor) -> Tensor:
        k2 = torch.arange(z.shape[-1], dtype=z.dtype, device=z.device) ** 2
        return (z.abs() * k2).sum(-1).mean()


class _Base(nn.Module):
    name = ""

    def __init__(self, width: int = 256, dec_width: int = M.DEC_WIDTH):
        super().__init__()
        self.encoder = M.Encoder(width=width)            # ראשון: אותו אתחול כמו ב־ChebModel
        self.decoder = M.LearnedDecoder(width=dec_width)  # שני

    def decode(self, z: Tensor) -> Tensor:
        return self.decoder(z)

    def reg(self, z: Tensor) -> Tensor:
        return z.new_zeros(())


class MatrixModel(_Base):
    name = "matrix"

    def __init__(self, width: int = 256, dec_width: int = M.DEC_WIDTH):
        super().__init__(width, dec_width)
        self.clamp = SchattenClamp()

    def encode(self, x: Tensor) -> Tensor:
        return self.clamp(self.encoder(x).unflatten(-1, (3, 3))).flatten(-2)

    @staticmethod
    def compose(z_outer: Tensor, z_inner: Tensor) -> Tensor:
        return (z_outer.unflatten(-1, (3, 3)) @ z_inner.unflatten(-1, (3, 3))).flatten(-2)


class LatentMLPModel(_Base):
    name = "latent_mlp"

    def __init__(self, width: int = 256, dec_width: int = M.DEC_WIDTH, mlp_width: int = MLP_WIDTH):
        super().__init__(width, dec_width)
        self.clamp = L2Clamp()
        self.composer = nn.Sequential(nn.Linear(2 * LATENT, mlp_width), nn.SiLU(),
                                      nn.Linear(mlp_width, mlp_width), nn.SiLU(),
                                      nn.Linear(mlp_width, LATENT))           # שלישי

    def encode(self, x: Tensor) -> Tensor:
        return self.clamp(self.encoder(x))

    def compose(self, z_outer: Tensor, z_inner: Tensor) -> Tensor:
        z_outer, z_inner = torch.broadcast_tensors(z_outer, z_inner)
        return self.composer(torch.cat([z_outer, z_inner], -1))


class AdditiveModel(_Base):
    name = "additive"

    def __init__(self, width: int = 256, dec_width: int = M.DEC_WIDTH):
        super().__init__(width, dec_width)
        self.clamp = L2Clamp()

    def encode(self, x: Tensor) -> Tensor:
        return self.clamp(self.encoder(x))

    @staticmethod
    def compose(z_outer: Tensor, z_inner: Tensor) -> Tensor:
        return z_outer + z_inner


_CLASSES = {"cheb": ChebModel, "matrix": MatrixModel, "latent_mlp": LatentMLPModel, "additive": AdditiveModel}


def build(name: str, width: int = 256, dec_width: int = M.DEC_WIDTH) -> nn.Module:
    if name not in _CLASSES:
        raise ValueError(f"unknown model {name!r}; expected one of {NAMES}")
    return _CLASSES[name](width, dec_width)


def rollout(model, zs: list[Tensor]) -> Tensor:
    """[z_1..z_k] → z_k∘…∘z_1, כ־acc = compose(z_t, acc) (הסוגריים הקנוניים, כמו ב־cheb_engine)."""
    acc = zs[0]
    for z in zs[1:]:
        acc = model.compose(z, acc)
    return acc


def all_bracketings(model, zs: list[Tensor]) -> list[tuple[str, Tensor]]:
    """כל Catalan(k−1) עצי הסוגריים של z_k∘…∘z_1, באותו סדר כמו cheb_engine.all_bracketings."""
    k = len(zs)
    fn, names = zs[::-1], [f"a{k - i}" for i in range(k)]

    def trees(i: int, j: int) -> list[tuple[str, Tensor]]:
        if j - i == 1:
            return [(names[i], fn[i])]
        out = []
        for s in range(i + 1, j):
            for ln, lv in trees(i, s):
                for rn, rv in trees(s, j):
                    out.append((f"({ln}∘{rn})", model.compose(lv, rv)))
        return out

    return trees(0, k)


# ---------- עלות ----------

def param_counts(model: nn.Module) -> dict:
    enc = sum(p.numel() for p in model.encoder.parameters())
    dec = sum(p.numel() for p in model.decoder.parameters())
    total = sum(p.numel() for p in model.parameters())
    return {"encoder": enc, "decoder": dec, "composer": total - enc - dec, "total": total}


def compose_flops(name: str, n_deg: int = M.N) -> dict:
    """FLOPs להרכבה אחת של זוג (מכפלה + חיבור = 2 FLOPs; פעולה אלמנטרית = 1).

    cheb: ‏g בצמתים (n×9 מכפלות־חיבור), Clenshaw (4 פעולות לצומת לכל אחת מ־8 האיטרציות,
    ועוד 3 בסוף), הטלה (n×9), ומשקלות (9). n = 37.
    latent_mlp: שלוש שכבות לינאריות עם bias, ו־SiLU (4 פעולות: exp, חיבור, חילוק, כפל) על 128 נוירונים.
    """
    L = n_deg + 1
    if name == "cheb":
        n = (n_deg * n_deg + n_deg) // 2 + 1
        mm = 2 * (n * L) * 2
        ew = 4 * n * n_deg + 3 * n + L
    elif name == "matrix":
        mm, ew = 2 * 27, 0
    elif name == "latent_mlp":
        h = MLP_WIDTH
        mm = 2 * (2 * L * h + h * h + h * L)
        ew = (h + h + L) + 4 * 2 * h
    elif name == "additive":
        mm, ew = 0, L
    else:
        raise ValueError(name)
    return {"matmul": mm, "elementwise": ew, "total": mm + ew}
