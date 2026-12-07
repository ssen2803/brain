"""ספרינט 4: השוואה מבוקרת בין ארבע אלגברות לטנטיות (HPO, ריצה ראשית מזווגת, probes).

הרצה (מהשורש של הריפו, באינטרפרטר עם CUDA):
    python -m stage_a.sprint4 hpo    --out results/sprint4 --workers 10
    python -m stage_a.sprint4 main   --out results/sprint4 --workers 10
    python -m stage_a.sprint4 probes --out results/sprint4 --workers 8

כל ריצה היא תהליך נפרד (`job`) שכותב `done.json` בסוף, ולכן אפשר להמשיך אחרי עצירה.
הצעד חסום ב־dispatch של פייתון ולא בחישוב, לכן תהליכים מקבילים, חוט CPU אחד לכל אחד.
המפרט: docs/specs/2026-12-07-stage-a-sprint4.md.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from stage_a import baselines as B
from stage_a import precision_report, set_precision_policy
from stage_a import train_sanity as T
from stage_a import train_sanity_3b as T3
from stage_a import train_sanity_3b_v2 as V2

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Config4(V2.Config3bV2):
    model: str = "cheb"
    device: str = "cuda"
    lam_reg: float = 1e-3


def base_config(model: str, **over) -> Config4:
    """ברירות המחדל המשותפות. L_reg קיים רק לצ'בישב (באחרים אין קטיעה שצריך לרסן)."""
    cfg = Config4(model=model, lam_reg=1e-3 if model == "cheb" else 0.0)
    if os.environ.get("SPRINT4_SMOKE") == "1":                    # הרצת עשן של כל הצינור
        cfg = replace(cfg, steps=300, warmup_fixed=50, ramp=50, eval_every=50, log_every=50,
                      probe_steps=200, probe_eval_every=50)
    return replace(cfg, **over)


# ---------- רישום מראש: רשת ה־HPO וכלל הבחירה ----------

HPO_GRID = {
    "cheb": [{"lam_reg": lr, "lam_eq": le} for le in (1.0, 3.0) for lr in (1e-3, 3e-3, 1e-2)],
    **{m: [{"lr": lr, "lam_eq": le} for le in (1.0, 3.0) for lr in (5e-4, 1e-3, 2e-3)]
       for m in ("matrix", "latent_mlp", "additive")},
}
HPO_SEEDS = (0, 1)
MAIN_SEEDS = tuple(range(10))
DRIFT_MAX = 3.0                    # ‏val L_eq בסוף האימון ÷ ב־checkpoint, בשני הזרעים
ENERGY_MIN = V2.ENERGY_MIN         # לצ'בישב בלבד, כמו ב־3b-v2


def hpo_tag(model: str, ci: int, seed: int) -> str:
    return f"hpo/{model}/c{ci}/s{seed}"


def main_tag(model: str, seed: int) -> str:
    return f"main/{model}/s{seed}"


# ---------- דאטה ----------

def data_file(out: Path) -> Path:
    return out / "data" / "pairs.npz"


def ensure_data(out: Path) -> None:
    f = data_file(out)
    if f.exists():
        return
    f.parent.mkdir(parents=True, exist_ok=True)
    cfg = Config4()
    t0 = time.time()
    tr, va = T.make_pairs(cfg.n_train, cfg.seed_train_data), T.make_pairs(cfg.n_val, cfg.seed_val_data)
    np.savez(f, **{f"train_{k}": getattr(tr, k).numpy() for k in ("x1", "x2", "x12")},
             **{f"val_{k}": getattr(va, k).numpy() for k in ("x1", "x2", "x12")})
    print(f"data cached in {time.time() - t0:.0f}s -> {f}", flush=True)


def load_data(out: Path) -> tuple[T.PairSet, T.PairSet, T.Norms]:
    d = np.load(data_file(out))
    tr = T.PairSet(*(torch.from_numpy(d[f"train_{k}"]) for k in ("x1", "x2", "x12")))
    va = T.PairSet(*(torch.from_numpy(d[f"val_{k}"]) for k in ("x1", "x2", "x12")))
    return tr, va, T.make_norms(tr, Config4().var_floor_frac, floor="trace")


# ---------- ריצה בודדת ----------

def run_dir(out: Path, tag: str) -> Path:
    return out / "runs" / tag


def is_done(out: Path, tag: str) -> bool:
    return (run_dir(out, tag) / "done.json").exists()


def load_hist(out: Path, tag: str) -> dict:
    return json.loads((run_dir(out, tag) / "hist.json").read_text(encoding="utf-8"))


def load_model(out: Path, tag: str, device: str = "cpu"):
    ck = torch.load(run_dir(out, tag) / "model.pt", map_location=device, weights_only=True)
    m = B.build(ck["config"]["model"], ck["config"]["width"], ck["config"]["dec_width"]).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck


def job_train(out: Path, tag: str, model: str, seed: int, overrides: dict) -> None:
    set_precision_policy()
    torch.set_num_threads(1)
    cfg = base_config(model, **overrides)
    train, val, norms = load_data(out)
    net, hist = T.train_one(cfg, seed, train, val, norms, verbose=True)
    at_best, end = V2.val_at_best(hist), hist["val"][-1]
    rec = {"tag": tag, "model": model, "seed": seed, "overrides": overrides, "config": asdict(cfg),
           "switch_step": hist["switch_step"], "best_step": hist["best_step"], "seconds": hist["seconds"],
           "val": hist["val"], "val_at_best": at_best, "val_end": end,
           "drift": end["eq"] / max(at_best["eq"], 1e-30),
           "energy_val": V2.val_energy(net, val.to(cfg.device)) if model == "cheb" else None,
           "summary": hist["summary"], "params": B.param_counts(net), "precision": precision_report()}
    d = run_dir(out, tag)
    torch.save({"state_dict": net.state_dict(), "config": asdict(cfg), "seed": seed,
                "best_step": hist["best_step"]}, d / "model.pt")
    (d / "hist.json").write_text(json.dumps(rec), encoding="utf-8")
    (d / "done.json").write_text(json.dumps({"seconds": hist["seconds"]}), encoding="utf-8")
    print(f"done {tag}: best step {hist['best_step']}, val select {at_best['select']:.3e}, "
          f"drift {rec['drift']:.2f}, {hist['seconds']:.0f}s", flush=True)


def job_probe(out: Path, tag: str, model_tag: str, seed: int) -> None:
    set_precision_policy()
    torch.set_num_threads(1)
    net, ck = load_model(out, model_tag, "cuda")
    cfg = replace(base_config(ck["config"]["model"]), **{k: ck["config"][k] for k in ("lr", "lam_eq", "lam_reg")})
    train, val, norms = load_data(out)
    probe, info = T3.train_probe(net, train.to("cuda"), val.to("cuda"), norms, cfg, seed)
    d = run_dir(out, tag)
    torch.save({"state_dict": probe.state_dict(), "info": info, "model_tag": model_tag}, d / "probe.pt")
    (d / "done.json").write_text(json.dumps(info, default=float), encoding="utf-8")


# ---------- מאגר תהליכים ----------

def run_pool(out: Path, jobs: list[dict], workers: int) -> list[str]:
    """jobs: {"tag", "argv"}. מריץ עד `workers` תהליכים במקביל; מדלג על מה שכבר הסתיים."""
    pending = [j for j in jobs if not is_done(out, j["tag"])]
    print(f"{len(jobs) - len(pending)} of {len(jobs)} jobs already done; running {len(pending)} "
          f"with {workers} workers", flush=True)
    running, failed, t0 = [], [], time.time()
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    while pending or running:
        while pending and len(running) < workers:
            j = pending.pop(0)
            d = run_dir(out, j["tag"])
            d.mkdir(parents=True, exist_ok=True)
            log = open(d / "log.txt", "w", encoding="utf-8")
            p = subprocess.Popen([sys.executable, "-m", "stage_a.sprint4", *j["argv"]], cwd=ROOT,
                                 stdout=log, stderr=subprocess.STDOUT, env=env)
            running.append((p, j, log))
        time.sleep(5)
        still = []
        for p, j, log in running:
            if p.poll() is None:
                still.append((p, j, log))
                continue
            log.close()
            ok = p.returncode == 0 and is_done(out, j["tag"])
            if not ok:
                failed.append(j["tag"])
            n_done = sum(is_done(out, x["tag"]) for x in jobs)
            print(f"[{time.time() - t0:6.0f}s] {'ok  ' if ok else 'FAIL'} {j['tag']} "
                  f"({n_done}/{len(jobs)} done)", flush=True)
        running = still
    if failed:
        print(f"FAILED jobs: {failed}", flush=True)
    return failed


def train_argv(out: Path, tag: str, model: str, seed: int, over: dict) -> list[str]:
    return ["job", "--out", str(out), "--tag", tag, "--model", model, "--seed", str(seed),
            "--overrides", json.dumps(over)]


# ---------- HPO ----------

def hpo_jobs(out: Path) -> list[dict]:
    jobs = []
    for seed in HPO_SEEDS:                          # זרע 0 של כל הקונפיגורציות קודם
        for model in B.NAMES:
            for ci, over in enumerate(HPO_GRID[model]):
                tag = hpo_tag(model, ci, seed)
                jobs.append({"tag": tag, "argv": train_argv(out, tag, model, seed, over)})
    return jobs


def hpo_select(out: Path) -> dict:
    """הכלל הרשום מראש: כשירות (drift ≤ 3 בשני הזרעים; לצ'בישב גם אנרגיה ≥ 0.10),
    ואז ה־select הממוצע הנמוך ביותר על ולידציה של k=2. שוויון: הקונפיגורציה המוקדמת ברשת."""
    sel = {}
    for model in B.NAMES:
        rows = []
        for ci, over in enumerate(HPO_GRID[model]):
            recs = [load_hist(out, hpo_tag(model, ci, s)) for s in HPO_SEEDS]
            row = {"config_id": ci, "overrides": over,
                   "select": [r["val_at_best"]["select"] for r in recs],
                   "comp": [r["val_at_best"]["comp"] for r in recs],
                   "eq": [r["val_at_best"]["eq"] for r in recs],
                   "drift": [r["drift"] for r in recs], "best_step": [r["best_step"] for r in recs],
                   "energy_val": [r["energy_val"] for r in recs]}
            row["criterion"] = float(np.mean(row["select"]))
            row["stable"] = all(d <= DRIFT_MAX for d in row["drift"])
            row["no_collapse"] = model != "cheb" or all(e >= ENERGY_MIN for e in row["energy_val"])
            row["eligible"] = row["stable"] and row["no_collapse"]
            rows.append(row)
        pool = [r for r in rows if r["eligible"]] or rows
        best = min(pool, key=lambda r: (r["criterion"], r["config_id"]))
        sel[model] = {"rows": rows, "chosen": best["config_id"], "overrides": best["overrides"],
                      "any_eligible": any(r["eligible"] for r in rows)}
    return sel


def write_frozen(out: Path, sel: dict, spec_path: Path) -> None:
    from stage_a import git_head
    (out / "hpo").mkdir(parents=True, exist_ok=True)
    (out / "hpo" / "hpo_selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    L = ["# ספרינט 4: היפר־פרמטרים מוקפאים", "",
         f"נוצר אוטומטית מתוצאות ה־HPO (`results/sprint4/hpo/hpo_selection.json`), commit של הקוד `{git_head()}`.",
         "הכלל נרשם מראש ב־`docs/specs/2026-12-07-stage-a-sprint4.md`: כשירות (drift ≤ 3 בשני הזרעים, "
         "ולצ'בישב גם אנרגיה בדרגות ≥ 2 של לפחות 0.10), ואז ה־select הממוצע הנמוך ביותר (ולידציה של k=2 בלבד).",
         "", "## הבחירה", "", "| מודל | קונפיגורציה | ההיפר־פרמטרים | select ממוצע | יש קונפיגורציה כשירה |",
         "|---|---|---|---|---|"]
    for m in B.NAMES:
        s = sel[m]
        r = s["rows"][s["chosen"]]
        full = asdict(base_config(m, **s["overrides"]))
        hp = ", ".join(f"`{k}={full[k]:g}`" for k in ("lr", "lam_eq", "lam_comp", "lam_reg"))
        L.append(f"| {B.LABELS[m]} | c{s['chosen']} | {hp} | {r['criterion']:.4e} | "
                 f"{'כן' if s['any_eligible'] else '**לא** (נבחר המינימום מכל הרשת)'} |")
    L += ["", "שאר ההגדרות זהות לכל המודלים: 30,000 צעדים, batch 256, AdamW (weight decay 1e-4), clip 1.0, "
          "warmup קבוע של 500 צעדים, ramp של 1,500, cosine עד 0.1·lr, `tr Cov(z) ≥ 0.15`, eval כל 500 צעדים.", ""]
    for m in B.NAMES:
        L += [f"## {B.LABELS[m]}", "",
              "| c | ההיפר־פרמטרים | select (זרע 0 / 1) | L_eq ב־checkpoint | drift (0 / 1) | צעד ה־checkpoint | אנרגיה | כשיר |",
              "|---|---|---|---|---|---|---|---|"]
        for r in sel[m]["rows"]:
            hp = ", ".join(f"{k}={v:g}" for k, v in r["overrides"].items())
            en = " / ".join(f"{e:.3f}" for e in r["energy_val"]) if m == "cheb" else "–"
            mark = " ✓" if r["config_id"] == sel[m]["chosen"] else ""
            L.append(f"| c{r['config_id']}{mark} | {hp} | " + " / ".join(f"{v:.3e}" for v in r["select"])
                     + " | " + " / ".join(f"{v:.2e}" for v in r["eq"]) + " | "
                     + " / ".join(f"{v:.2f}" for v in r["drift"]) + " | "
                     + " / ".join(str(v) for v in r["best_step"]) + f" | {en} | "
                     + ("כן" if r["eligible"] else "לא") + " |")
        L.append("")
    spec_path.write_text("\n".join(L), encoding="utf-8")


# ---------- ריצה ראשית ו־probes ----------

def frozen_overrides(out: Path) -> dict:
    sel = json.loads((out / "hpo" / "hpo_selection.json").read_text(encoding="utf-8"))
    return {m: (sel[m]["chosen"], sel[m]["overrides"]) for m in B.NAMES}


def main_manifest(out: Path) -> dict:
    """זרעים 0, 1 הם ריצות ה־HPO של הקונפיגורציה שנבחרה (האימון דטרמיניסטי, אז זה אותו מודל)."""
    fr = frozen_overrides(out)
    return {m: {s: (hpo_tag(m, fr[m][0], s) if s in HPO_SEEDS else main_tag(m, s)) for s in MAIN_SEEDS}
            for m in B.NAMES}


def main_jobs(out: Path) -> list[dict]:
    fr = frozen_overrides(out)
    return [{"tag": main_tag(m, s), "argv": train_argv(out, main_tag(m, s), m, s, fr[m][1])}
            for s in MAIN_SEEDS if s not in HPO_SEEDS for m in B.NAMES]


def probe_jobs(out: Path) -> list[dict]:
    man = main_manifest(out)
    return [{"tag": f"probes/{m}/s{s}",
             "argv": ["probe", "--out", str(out), "--tag", f"probes/{m}/s{s}", "--model-tag", man[m][s],
                      "--seed", str(s)]}
            for s in HPO_SEEDS for m in B.NAMES]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Stage A sprint 4: controlled comparison of latent algebras")
    p.add_argument("cmd", choices=["hpo", "main", "probes", "job", "probe"])
    p.add_argument("--out", type=Path, default=Path("results/sprint4"))
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--tag")
    p.add_argument("--model")
    p.add_argument("--model-tag")
    p.add_argument("--seed", type=int)
    p.add_argument("--overrides", default="{}")
    a = p.parse_args(argv)
    out = a.out if a.out.is_absolute() else ROOT / a.out
    if a.cmd == "job":
        job_train(out, a.tag, a.model, a.seed, json.loads(a.overrides))
    elif a.cmd == "probe":
        job_probe(out, a.tag, a.model_tag, a.seed)
    elif a.cmd == "hpo":
        ensure_data(out)
        failed = run_pool(out, hpo_jobs(out), a.workers)
        if failed:
            sys.exit(1)
        sel = hpo_select(out)
        smoke = os.environ.get("SPRINT4_SMOKE") == "1"
        write_frozen(out, sel, (out if smoke else ROOT / "docs" / "specs") / "sprint4_hpo_frozen.md")
        for m in B.NAMES:
            print(f"{m}: chosen c{sel[m]['chosen']} {sel[m]['overrides']} (eligible exists: {sel[m]['any_eligible']})")
    elif a.cmd == "main":
        failed = run_pool(out, main_jobs(out), a.workers)
        man = main_manifest(out)
        (out / "main_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
        sys.exit(1 if failed else 0)
    elif a.cmd == "probes":
        sys.exit(1 if run_pool(out, probe_jobs(out), a.workers) else 0)


if __name__ == "__main__":
    main()
