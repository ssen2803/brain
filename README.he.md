# brain: שלב A (פרויקט הקורס, ספרינטים 0–4)

[English](README.md)

אוטואנקודר הומומורפי עם לטנט צ'בישב: מקודד ממפה `f: [-1,1] → [-1,1]` (64 דגימות) ל־9 מקדמי צ'בישב (`N = 8`), והרכבה `compose(f, g) = f∘g` במנוע של 37 נקודות. ההשוואה היא מול שלוש אלגברות לטנטיות חלופיות.

השלב סגור בתגית `stage-a-course-final`. המפרטים שנרשמו מראש נמצאים ב־`docs/specs/`.

## סביבה ודטרמיניזם

| | שער 1, ‏3a, ‏3b, ‏3b-v2 | ספרינט 4, האבחון הפוסט־הוק, הבדיקות הסופיות |
|---|---|---|
| חומרה | CPU | NVIDIA GeForce RTX 3050 6GB Laptop GPU, ‏CUDA 12.8 |
| פייתון | 3.14.7 (`C:\Python314\python.exe`) | 3.12.10 (`C:\Users\Sean\arch to imge\.venv\Scripts\python.exe`) |
| torch | 2.14.0+cpu | 2.11.0+cu128 |
| numpy | 2.5.2 | 2.5.4 |
| אחר | matplotlib 3.11.1, ‏pytest 8.4.2 | matplotlib 3.11.2, ‏scipy 1.18.1, ‏pytest 9.2.0 |

הסביבה של CUDA שייכת לפרויקט אחר ומשמשת כאן לקריאה בלבד. לא הותקן בה דבר.

מדיניות הדיוק אחידה, ונקבעת ב־`stage_a.set_precision_policy()`:

- FP32 IEEE בכל המודלים (בלי autocast, ‏bf16 או fp16). ההתאמות האבחוניות רצות ב־FP64.
- `torch.backends.cuda.matmul.allow_tf32 = False` ו־`torch.backends.cudnn.allow_tf32 = False`.
- `torch.set_float32_matmul_precision("highest")`.
- `cudnn.benchmark = False`, ‏`cudnn.deterministic = True`, ‏`torch.use_deterministic_algorithms(True)`.
- `CUBLAS_WORKSPACE_CONFIG=:4096:8`, נקבע ב־import של `stage_a`.

`stage_a.precision_report()` מחזיר את המצב בפועל, וכל קובץ JSON של תוצאות שומר אותו יחד עם ה־commit.

האימון דטרמיניסטי לכל זרע על אותה חומרה. תוצאות ספרינט 4 (GPU) אינן זהות ביט־לביט לאלה של 3b-v2 (CPU).

## שחזור

כל הפקודות רצות משורש הריפו:

```powershell
$CPU  = "C:\Python314\python.exe"
$CUDA = "C:\Users\Sean\arch to imge\.venv\Scripts\python.exe"
```

| שלב | פקודה | זמן משוער |
|---|---|---|
| בדיקות | `& $CUDA -m pytest stage_a/tests` | ~1 דקה |
| שער 1: רצפת האורקל | `& $CPU -m stage_a.oracle_eval --out results/gate1` | ~1 דקה |
| ספרינט 3a: מפענח אנליטי | `& $CPU -m stage_a.train_sanity --out results/sanity_3a` | ~5 דקות |
| ספרינט 3b: מפענח נלמד | `& $CPU -m stage_a.train_sanity_3b --out results/sanity_3b` | ~17 דקות |
| אבחון ה־retract של 3b | `& $CPU -m stage_a.diag_latent --regen` (משחזר ושומר את המשקלים של 3b), ואחר כך `& $CPU -m stage_a.diag_latent` | |
| ספרינט 3b-v2 | `& $CPU -m stage_a.train_sanity_3b_v2 --out results/sanity_3b_v2` | ~42 דקות |
| ספרינט 4: HPO | `& $CUDA -m stage_a.sprint4 hpo --out results/sprint4 --workers 10` (כותב גם את `docs/specs/sprint4_hpo_frozen.md`) | שעות |
| ספרינט 4: ריצה ראשית | `& $CUDA -m stage_a.sprint4 main --out results/sprint4 --workers 10` | שעות |
| ספרינט 4: probes | `& $CUDA -m stage_a.sprint4 probes --out results/sprint4 --workers 8` | |
| ספרינט 4: הערכה ודוח | `& $CUDA -m stage_a.eval_sprint4 --out results/sprint4` | ~2 דקות |
| אבחון retract פוסט־הוק | `& $CUDA -m stage_a.retract_posthoc` | ~2 דקות |

הערות:

- ריצות ספרינט 4 הן תהליכים נפרדים שכותבים `done.json`, ולכן אפשר לעצור אותן ולהמשיך מאותה נקודה.
- `SPRINT4_SMOKE=1` מריץ גרסה מקוצרת לבדיקת הצנרת.
- האבחון הפוסט־הוק קורא את ה־checkpoints של ספרינט 4 בלבד, ואינו מאמן.
- ה־checkpoints (`*.pt`), הדאטה השמור (`*.npz`) ויומני הריצות (`results/sprint4/runs/`) אינם ב־git, כי אפשר לשחזר אותם בפקודות שלמעלה.

## מפת התוצרים

| שלב | דוח | גרפים |
|---|---|---|
| שער 1 | `results/gate1/gate1_report.md` | `results/gate1/t_vs_k_by_N.png`, ‏`results/gate1/exit_rates.png`, ‏`results/gate1/lipschitz_hist.png` |
| 3a | `results/sanity_3a/sanity_report.md` | `results/sanity_3a/train_curves.png`, ‏`results/sanity_3a/grad_stability.png` |
| 3b | `results/sanity_3b/sanity_3b_report.md`, ‏`results/sanity_3b/latent_functions_diag.md` | `results/sanity_3b/train_curves.png`, ‏`results/sanity_3b/grad_stability.png`, ‏`results/sanity_3b/latent_vs_truth.png`, ‏`results/sanity_3b/latent_functions_diag.png` |
| 3b-v2 | `results/sanity_3b_v2/sanity_3b_v2_report.md` | `results/sanity_3b_v2/train_curves.png`, ‏`results/sanity_3b_v2/grad_stability.png`, ‏`results/sanity_3b_v2/latent_vs_truth.png`, ‏`results/sanity_3b_v2/latent_functions_diag.png` |
| ספרינט 4 | `results/sprint4/sprint4_report.md` | `results/sprint4/e_out_by_k.png`, ‏`results/sprint4/paired_ratios.png`, ‏`results/sprint4/reencode_ratio.png`, ‏`results/sprint4/retrieval.png`, ‏`results/sprint4/val_curves.png` |
| אבחון פוסט־הוק | `results/sprint4/retract_posthoc.md` | `results/sprint4/latent_functions_c5.png` |

לכל דוח יש קובץ JSON מלא באותה תיקייה (`gate1.json`, ‏`sanity.json`, ‏`sanity_3b.json`, ‏`sanity_3b_v2.json`, ‏`sprint4.json`, ‏`retract_posthoc.json`). בחירת ה־HPO של ספרינט 4 נמצאת ב־`results/sprint4/hpo/hpo_selection.json`, ומיפוי הזרעים ל־checkpoints ב־`results/sprint4/main_manifest.json`.

## מבנה הקוד

- `stage_a/data_gen.py`: משפחות המפות והשרשראות.
- `stage_a/cheb_engine.py`: מנוע ההרכבה.
- `stage_a/models.py`, ‏`stage_a/baselines.py`: המודלים, כולל ארבע האלגברות של ספרינט 4.
- `stage_a/train_sanity*.py`, ‏`stage_a/sprint4.py`: האימון.
- `stage_a/oracle_eval.py`, ‏`stage_a/sanity_eval*.py`, ‏`stage_a/eval_sprint4.py`: ההערכה והדוחות.
- `stage_a/diag_latent.py`, ‏`stage_a/retract_posthoc.py`: אבחון הלטנט.
- `stage_a/tests/`: הבדיקות.

## רישיון

MIT. ראו [`LICENSE`](LICENSE).
