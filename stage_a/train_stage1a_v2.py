"""שלב 1a-v2: הכנה, ‏Mini-HPO על זרעים 0–1, ריצות זרעים 2–4 ו־probes.

הרצה (משורש הריפו, באינטרפרטר עם CUDA):
    python -m stage_a.train_stage1a_v2 prepare
    python -m stage_a.train_stage1a_v2 hpo --workers 6     # λ_hp ∈ {0.01, 0.03, 0.1} × זרעים {0, 1}
    python -m stage_a.train_stage1a_v2 main --workers 5    # זרעים 2–4, ואז 5 probes

המפרט: docs/specs/2026-12-08-stage-1a-v2.md (סעיפים 3–5).

לולאת האימון היא `train_sanity.train_one` של שלב א׳ בלי שינוי. היא לא מעבירה את מספר הצעד, ולכן
`compute_losses_v2` סופרת את קריאות האימון שלה (grad פעיל) ומצליבה בכל צעד את ה־`w` הצפוי מהמונה
מול ה־`w` שהלולאה העבירה. ‏`STAGE1A_V2_SMOKE=1` מריץ גרסה מקוצרת לתיקייה `results/stage_1a_v2_smoke`.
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
from numpy.polynomial import chebyshev as C

from stage_a import baselines as B
from stage_a import data_gen as G
from stage_a import losses_1a as LS
from stage_a import models as M
from stage_a import precision_report, set_precision_policy
from stage_a import sprint4 as S4
from stage_a import train_sanity as T
from stage_a import train_sanity_3b as T3
from stage_a import train_sanity_3b_v2 as V2
from stage_a import train_stage1a as TR

SMOKE = os.environ.get("STAGE1A_V2_SMOKE") == "1"
OUT = S4.ROOT / "results" / ("stage_1a_v2_smoke" if SMOKE else "stage_1a_v2")
S4_OUT = TR.S4_OUT
S1A_OUT = S4.ROOT / "results" / "stage_1a"
SEEDS = (0, 1, 2, 3, 4)
HPO_SEEDS = (0, 1)
MAIN_SEEDS = (2, 3, 4)
LAM_HP_GRID = (0.01, 0.03, 0.1)
ADMISSIBILITY = {"L_id_max": 1.0e-3, "drift_max": 1.5, "clip_max": 0.15, "energy_min": 0.15, "c_type_min": 0.90}
SYNC_TOL = 1e-9


@dataclass
class Config1Av2(TR.Config1A):
    lam_id: float = 3.0
    lam_tail: float = 0.0
    lam_hp: float = 0.03
    gamma_h1: float = 0.3
    h1_start: int = 1000
    h1_end: int = 3000


def base_config(**over) -> Config1Av2:
    cfg = Config1Av2(model="cheb")
    if SMOKE:
        cfg = replace(cfg, steps=300, warmup_fixed=50, ramp=50, eval_every=50, log_every=50,
                      probe_steps=200, probe_eval_every=50, h1_start=100, h1_end=200)
    return replace(cfg, **over)


def schedule(step: int, cfg: Config1Av2) -> dict:
    return LS.schedule_v2(step, cfg.warmup_fixed, cfg.ramp, cfg.h1_start, cfg.h1_end, cfg.gamma_h1)


# ---------- ההפסדים ----------

_STEP = [0]


def reset_step_counter() -> None:
    _STEP[0] = 0


def steps_counted() -> int:
    return _STEP[0]


def compute_losses_v2(model, b: T.PairSet, norms: T.Norms, w: float, cfg: Config1Av2):
    """מפרט סעיף 3.3: ‏L_rec + γ·S_rec + w·(λ_eq·L_eq + λ_comp·L_comp) + γ·S_comp + λ_id·L_id + λ_hp·L_hp + λ_var·L_var."""
    if torch.is_grad_enabled():                                   # קריאת אימון
        sch = schedule(_STEP[0], cfg)
        if abs(sch["w"] - w) > SYNC_TOL:
            raise RuntimeError(f"schedule out of sync at counted step {_STEP[0]}: loop w={w}, expected {sch['w']}")
        gamma = sch["gamma_h1"]
        _STEP[0] += 1
    else:                                                         # ולידציה: ה־select הוא rec + eq + comp ב־L2
        gamma = 0.0
    B_ = len(b)
    X = torch.cat([b.x1, b.x2, b.x12])
    Z = model.encode(X)
    z1, z2, z12 = Z[:B_], Z[B_:2 * B_], Z[2 * B_:]
    X_hat = model.decode(Z)
    rec_i = ((X_hat - X) ** 2).mean(1) / norms.var_x
    pred = model.compose(z2, z1)                                  # x12 = x2∘x1
    tgt = z12.detach() if cfg.stop_grad_target else z12
    denom = z12.detach().var(0).sum().clamp_min(1e-12)
    eq_i = ((pred - tgt) ** 2).sum(1) / denom
    out12 = model.decode(pred)
    comp_i = ((out12 - b.x12) ** 2).mean(1) / norms.var_x12
    var_pen = T.variance_penalty(Z, norms, cfg)
    xa, za = TR._anchors(X.device, X.dtype)
    lid = LS.identity_anchor_loss(model.encode(xa), za)
    hp = LS.high_pass_loss(Z)
    zero = Z.new_zeros(())
    rec, comp = rec_i.mean(), comp_i.mean()
    slope_r = slope_c = zero
    if gamma > 0:
        slope_r, slope_c = LS.slope_loss(X_hat, X), LS.slope_loss(out12, b.x12)
    total = (rec + gamma * slope_r + w * (cfg.lam_eq * eq_i.mean() + cfg.lam_comp * comp) + gamma * slope_c
             + cfg.lam_id * lid + cfg.lam_hp * hp + cfg.lam_var * var_pen)
    per_pair = rec_i.view(3, B_).mean(0) + w * (cfg.lam_eq * eq_i + cfg.lam_comp * comp_i)
    parts = {k: v.detach() for k, v in (("rec", rec), ("eq", eq_i.mean()), ("comp", comp), ("reg", zero),
                                         ("var", var_pen), ("id", lid), ("hp", hp),
                                         ("slope_rec", slope_r), ("slope_comp", slope_c))}
    parts["gamma"] = Z.new_tensor(gamma)
    parts["p99"] = torch.quantile(per_pair.detach(), 0.99)
    return total, parts


def _hp_groups(z1: torch.Tensor, z2: torch.Tensor, z12: torch.Tensor) -> dict:
    """‏L_hp על השלישייה (הכמות שמאומנת), ובנפרד על הבודדות ועל ההרכבות."""
    f = lambda z: float(LS.high_pass_loss(z.double()))           # noqa: E731
    return {"triplet": f(torch.cat([z1, z2, z12])), "singles": f(torch.cat([z1, z2])), "x12": f(z12)}


@torch.no_grad()
def val_hp(model, val: T.PairSet) -> dict:
    return _hp_groups(model.encode(val.x1), model.encode(val.x2), model.encode(val.x12))


def truth_hp(val: T.PairSet) -> dict:
    """אותו פירוק על האמת: התאמת LSQ מדרגה 8 לדגימות של הולידציה (קירוב ל־P_8, לא האורקל המדויק)."""
    V = C.chebvander(G.UNIFORM64, M.N)
    fit = lambda x: torch.tensor(np.linalg.lstsq(V, x.cpu().double().numpy().T, rcond=None)[0].T)  # noqa: E731
    return _hp_groups(fit(val.x1), fit(val.x2), fit(val.x12))


# ---------- ריצה בודדת ----------

def run_dir(tag: str) -> Path:
    return OUT / "runs" / tag


def is_done(tag: str) -> bool:
    return (run_dir(tag) / "done.json").exists()


def load_hist(tag: str) -> dict:
    return json.loads((run_dir(tag) / "hist.json").read_text(encoding="utf-8"))


def prepare_info() -> dict:
    return json.loads((OUT / "prepare.json").read_text(encoding="utf-8"))


def job_train(tag: str, seed: int, overrides: dict) -> None:
    set_precision_policy()
    torch.set_num_threads(1)
    T.compute_losses = compute_losses_v2
    reset_step_counter()
    cfg = base_config(**overrides)
    train, val, norms = S4.load_data(S4_OUT)
    net, hist = T.train_one(cfg, seed, train, val, norms, verbose=True)
    if steps_counted() != cfg.steps:
        raise RuntimeError(f"step counter {steps_counted()} != {cfg.steps}")
    at_best, end = V2.val_at_best(hist), hist["val"][-1]
    valx = val.to(cfg.device)
    eps = prepare_info()["eps"]["eps"]
    rec = {"tag": tag, "seed": seed, "overrides": overrides, "config": asdict(cfg),
           "switch_step": hist["switch_step"], "best_step": hist["best_step"], "seconds": hist["seconds"],
           "val": hist["val"], "val_at_best": at_best, "val_end": end,
           "drift": end["eq"] / max(at_best["eq"], 1e-30),
           "energy_val": V2.val_energy(net, valx), "val_type": TR.val_type(net, valx, TR.labels()["val"], eps),
           "val_tail": TR.val_tail(net, valx), "val_hp": val_hp(net, valx), "anchor": TR.val_anchor(net, cfg.device),
           "steps_counted": steps_counted(), "gamma_at_best": schedule(hist["best_step"] - 1, cfg)["gamma_h1"],
           "summary": hist["summary"], "params": B.param_counts(net), "precision": precision_report()}
    d = run_dir(tag)
    torch.save({"state_dict": net.state_dict(), "config": asdict(cfg), "seed": seed,
                "best_step": hist["best_step"]}, d / "model.pt")
    (d / "hist.json").write_text(json.dumps(rec), encoding="utf-8")
    (d / "done.json").write_text(json.dumps({"seconds": hist["seconds"]}), encoding="utf-8")
    print(f"done {tag}: best step {hist['best_step']}, val select {at_best['select']:.3e}, "
          f"drift {rec['drift']:.2f}, clip {hist['summary']['clip_rate_after_warmup']:.1%}, "
          f"L_id {rec['anchor']['L_id']:.2e}, energy {rec['energy_val']:.3f}, "
          f"C type {rec['val_type']['C']['type_preserved']:.3f}, L_hp {rec['val_hp']['triplet']:.2e}, {hist['seconds']:.0f}s",
          flush=True)


def job_probe(tag: str, model_tag: str, seed: int) -> None:
    set_precision_policy()
    torch.set_num_threads(1)
    net, ck = S4.load_model(OUT, model_tag, "cuda")
    cfg = base_config(lam_hp=ck["config"]["lam_hp"])
    train, val, norms = S4.load_data(S4_OUT)
    probe, info = T3.train_probe(net, train.to("cuda"), val.to("cuda"), norms, cfg, seed)
    d = run_dir(tag)
    torch.save({"state_dict": probe.state_dict(), "info": info, "model_tag": model_tag}, d / "probe.pt")
    (d / "done.json").write_text(json.dumps(info, default=float), encoding="utf-8")


def run_pool(jobs: list[dict], workers: int) -> list[str]:
    """כמו `train_stage1a.run_pool`, עם המודול והתיקייה של השלב הזה. מדלג על מה שכבר הסתיים."""
    pending = [j for j in jobs if not is_done(j["tag"])]
    print(f"{len(jobs) - len(pending)} of {len(jobs)} jobs already done; running {len(pending)} "
          f"with {workers} workers", flush=True)
    running, failed, t0 = [], [], time.time()
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    while pending or running:
        while pending and len(running) < workers:
            j = pending.pop(0)
            d = run_dir(j["tag"])
            d.mkdir(parents=True, exist_ok=True)
            log = open(d / "log.txt", "w", encoding="utf-8")
            p = subprocess.Popen([sys.executable, "-m", "stage_a.train_stage1a_v2", *j["argv"]], cwd=S4.ROOT,
                                 stdout=log, stderr=subprocess.STDOUT, env=env)
            running.append((p, j, log))
        time.sleep(5)
        still = []
        for p, j, log in running:
            if p.poll() is None:
                still.append((p, j, log))
                continue
            log.close()
            ok = p.returncode == 0 and is_done(j["tag"])
            if not ok:
                failed.append(j["tag"])
            print(f"[{time.time() - t0:6.0f}s] {'ok  ' if ok else 'FAIL'} {j['tag']} "
                  f"({sum(is_done(x['tag']) for x in jobs)}/{len(jobs)} done)", flush=True)
        running = still
    if failed:
        print(f"FAILED jobs: {failed}", flush=True)
    return failed


def train_job(tag: str, seed: int, over: dict) -> dict:
    return {"tag": tag, "argv": ["job", "--tag", tag, "--seed", str(seed), "--overrides", json.dumps(over)]}


# ---------- הכנה ----------

def prepare() -> dict:
    """‏eps מהכיול של 1א׳, והסקאלה של `L_hp` (שלישייה, בודדות, הרכבות): על האמת, על c5 (זרעים 0–4) ועל M1/M2 של 1א׳."""
    set_precision_policy()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p1a = json.loads((S1A_OUT / "prepare.json").read_text(encoding="utf-8"))
    t4 = np.load(S4_OUT / "data" / "test.npz")
    c9 = t4["c9"].reshape(-1, t4["c9"].shape[-1]).astype(np.float64)
    hp_truth = float(LS.high_pass_loss(torch.tensor(c9)))
    _, val, _ = S4.load_data(S4_OUT)
    hp_truth_val = truth_hp(val)
    valx = val.to("cuda")
    s4_man = json.loads((S4_OUT / "main_manifest.json").read_text(encoding="utf-8"))
    hp_c5 = {str(s): val_hp(S4.load_model(S4_OUT, s4_man["cheb"][str(s)], "cuda")[0], valx) for s in SEEDS}
    m1a = json.loads((S1A_OUT / "main_manifest.json").read_text(encoding="utf-8"))
    hp_1a = {f"{m}/s{s}": val_hp(S4.load_model(S1A_OUT, m1a[m]["tags"][s], "cuda")[0], valx)
             for m in ("m1", "m2") for s in ("0", "1")}
    info = {"eps": p1a["eps"], "eps_source": "results/stage_1a/prepare.json",
            "L_hp_truth_test_singles": hp_truth, "L_hp_truth_val_lsq": hp_truth_val, "L_hp_val_c5": hp_c5, "L_hp_val_stage_1a": hp_1a,
            "lam_hp_grid": list(LAM_HP_GRID), "admissibility": ADMISSIBILITY,
            "precision": precision_report(), "seconds": time.time() - t0}
    (OUT / "prepare.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"eps {info['eps']['eps']}; L_hp truth singles {hp_truth:.3e}; truth val (LSQ) {hp_truth_val}", flush=True)
    return info


# ---------- ‏Mini-HPO ----------

def hpo_tag(ci: int, seed: int) -> str:
    return f"hpo/c{ci}/s{seed}"


def _seed_row(tag: str) -> dict:
    h = load_hist(tag)
    return {"tag": tag, "select": h["val_at_best"]["select"], "energy_val": h["energy_val"],
            "c_type": h["val_type"]["C"]["type_preserved"], "drift": h["drift"],
            "clip": h["summary"]["clip_rate_after_warmup"], "L_id": h["anchor"]["L_id"], "val_hp": h["val_hp"],
            "best_step": h["best_step"], "gamma_at_best": h["gamma_at_best"], "val_tail_65": h["val_tail"]["65"]}


def admissible(r: dict) -> dict:
    a = ADMISSIBILITY
    checks = {"L_id": r["L_id"] <= a["L_id_max"], "drift": r["drift"] <= a["drift_max"],
              "clip": r["clip"] <= a["clip_max"], "energy": r["energy_val"] >= a["energy_min"],
              "c_type": r["c_type"] >= a["c_type_min"]}
    return {k: bool(v) for k, v in checks.items()}


def select(configs: list[dict]) -> dict:
    """כשירה רק אם כל התנאים עוברים בשני הזרעים; ואז ה־select הממוצע הנמוך; בשוויון מדויק, ה־λ_hp הקטן."""
    for c in configs:
        for r in c["seeds"].values():
            r["checks"] = admissible(r)
            r["admissible"] = all(r["checks"].values())
        c["admissible"] = all(r["admissible"] for r in c["seeds"].values())
        c["select_mean"] = float(np.mean([r["select"] for r in c["seeds"].values()]))
    pool = [c for c in configs if c["admissible"]]
    best = min(pool or configs, key=lambda c: (c["select_mean"], c["lam_hp"]))
    return {"chosen": {"ci": best["ci"], "lam_hp": best["lam_hp"], "select_mean": best["select_mean"]},
            "any_admissible": bool(pool), "configs": configs, "admissibility": ADMISSIBILITY}


def hpo(workers: int) -> dict:
    jobs = [train_job(hpo_tag(ci, s), s, {"lam_hp": lam}) for ci, lam in enumerate(LAM_HP_GRID) for s in HPO_SEEDS]
    if run_pool(jobs, workers):
        raise SystemExit("hpo failed")
    configs = [{"ci": ci, "lam_hp": lam, "seeds": {str(s): _seed_row(hpo_tag(ci, s)) for s in HPO_SEEDS}}
               for ci, lam in enumerate(LAM_HP_GRID)]
    sel = select(configs)
    (OUT / "hpo_selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    print(f"choice: c{sel['chosen']['ci']} lam_hp={sel['chosen']['lam_hp']} "
          f"mean select {sel['chosen']['select_mean']:.4e} (any admissible: {sel['any_admissible']})", flush=True)
    return sel


# ---------- אימות על 5 זרעים ----------

def manifest() -> dict:
    ch = json.loads((OUT / "hpo_selection.json").read_text(encoding="utf-8"))["chosen"]
    tags = {str(s): hpo_tag(ch["ci"], s) for s in HPO_SEEDS}
    tags.update({str(s): f"main/s{s}" for s in MAIN_SEEDS})
    return {"v2": {"overrides": {"lam_hp": ch["lam_hp"]}, "tags": tags,
                   "probes": {str(s): f"probes/s{s}" for s in SEEDS}}}


def main_runs(workers: int) -> None:
    man = manifest()
    (OUT / "main_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    v = man["v2"]
    jobs = [train_job(v["tags"][str(s)], s, v["overrides"]) for s in MAIN_SEEDS]
    if run_pool(jobs, workers):
        raise SystemExit("main failed")
    probes = [{"tag": v["probes"][str(s)],
               "argv": ["probe", "--tag", v["probes"][str(s)], "--model-tag", v["tags"][str(s)], "--seed", str(s)]}
              for s in SEEDS]
    if run_pool(probes, workers):
        raise SystemExit("probes failed")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "hpo", "main", "job", "probe"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag")
    ap.add_argument("--model-tag")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overrides", default="{}")
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        prepare()
    elif a.cmd == "hpo":
        hpo(a.workers)
    elif a.cmd == "main":
        main_runs(a.workers)
    elif a.cmd == "job":
        job_train(a.tag, a.seed, json.loads(a.overrides))
    elif a.cmd == "probe":
        job_probe(a.tag, a.model_tag, a.seed)


if __name__ == "__main__":
    main()
