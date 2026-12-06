"""שלב א': אלגברה לטנטית קבועה להרכבה לא־הפיכה (ספרינטים 1–2: מנוע ורצפת אורקל)."""
import torch


def set_precision_policy() -> None:
    """מדיניות הדיוק מהחוזה: FP32 IEEE בלי TF32, ואלגוריתמים דטרמיניסטיים."""
    if hasattr(torch.backends, "fp32_precision"):
        torch.backends.fp32_precision = "ieee"
    else:  # torch ישן יותר
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
