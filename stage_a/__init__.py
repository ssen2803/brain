"""שלב א': אלגברה לטנטית קבועה להרכבה לא־הפיכה (ספרינטים 1–4)."""
import os

# חייב לקרות לפני יצירת ה־context הראשון של CUDA, אחרת cuBLAS לא דטרמיניסטי.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402


def set_precision_policy() -> None:
    """מדיניות הדיוק מהחוזה: FP32 IEEE בלי TF32, בלי autocast, ואלגוריתמים דטרמיניסטיים (CPU ו־CUDA)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def precision_report() -> dict:
    """מצב הדגלים בפועל, לתיעוד בדוחות."""
    rep = {"torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
           "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
           "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
           "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
           "float32_matmul_precision": torch.get_float32_matmul_precision(),
           "cudnn_benchmark": torch.backends.cudnn.benchmark,
           "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    if torch.cuda.is_available():
        rep.update(cuda=torch.version.cuda, device_name=torch.cuda.get_device_name(0))
    return rep


def git_head() -> str:
    import subprocess
    from pathlib import Path
    try:
        return subprocess.check_output(["git", "rev-parse", "--short=10", "HEAD"], text=True,
                                       cwd=Path(__file__).resolve().parents[1]).strip()
    except Exception:
        return "unknown"


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(name)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return dev
