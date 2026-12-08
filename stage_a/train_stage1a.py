"""שלב 1א׳: הכנה, ‏HPO בזרע 0, הריצה הראשית (זרע 1) ו־probes.

הרצה (משורש הריפו, באינטרפרטר עם CUDA):
    python -m stage_a.train_stage1a prepare             # תוויות, כיול eps, תזמון 37/65, ייחוס c5
    python -m stage_a.train_stage1a hpo1 --workers 3    # M1: λ_tail ∈ {0, 1e-2, 1e-1}
    python -m stage_a.train_stage1a hpo2 --workers 2    # M2: γ_h1 ∈ {0.1, 0.3} עם ה־λ_tail שנבחר
    python -m stage_a.train_stage1a main --workers 4    # זרע 1 של M1 ו־M2, ואז 4 probes

המפרט: docs/specs/2026-12-08-stage-1a-spectral-fidelity.md (סעיפים 2, 3, 7, 8).

לולאת האימון היא `train_sanity.train_one` של שלב A בלי שינוי. בכל תהליך עבודה, `compute_losses`
של המודול מוחלף ב־`compute_losses_1a`, כך שגם `validate` משתמש בו. ההחלפה חיה רק בתוך התהליך.
‏`STAGE1A_SMOKE=1` מריץ גרסה מקוצרת לתיקייה `results/stage_1a_smoke`.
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
from stage_a import labels_1a as L
from stage_a import losses_1a as LS
from stage_a import metrics_type as MT
from stage_a import models as M
from stage_a import precision_report, set_precision_policy
from stage_a import sprint4 as S4
from stage_a import train_sanity as T
from stage_a import train_sanity_3b as T3
from stage_a import train_sanity_3b_v2 as V2

SMOKE = os.environ.get("STAGE1A_SMOKE") == "1"
OUT = S4.ROOT / "results" / ("stage_1a_smoke" if SMOKE else "stage_1a")
S4_OUT = S4.ROOT / "results" / "sprint4"
C5_TAGS = {"0": "hpo/cheb/c5/s0", "1": "hpo/cheb/c5/s1"}      # main_manifest.json של ספרינט 4
LMLP_TAGS = {"0": "hpo/latent_mlp/c2/s0", "1": "hpo/latent_mlp/c2/s1"}
LMLP_PROBES = {"0": "probes/latent_mlp/s0", "1": "probes/latent_mlp/s1"}
C5_PROBES = {"0": "probes/cheb/s0", "1": "probes/cheb/s1"}

M1_GRID = [{"lam_tail": v} for v in (0.0, 1e-2, 1e-1)]
M2_GAMMAS = (0.1, 0.3)
ENERGY_MIN = 0.15
TIMING = {"warm": 50, "steps": 300, "reps": 2, "lam_tail": 0.1, "max_overhead": 0.15, "max_rel_err": 0.02}


@dataclass
class Config1A(S4.Config4):
    lr: float = 1e-3
    lam_eq: float = 3.0
    lam_reg: float = 0.0
    lam_id: float = 1.0
    lam_tail: float = 0.0
    tail_nodes: int = LS.TAIL_NODES
    gamma_h1: float = 0.0


def base_config(**over) -> Config1A:
    cfg = Config1A(model="cheb")
    if SMOKE:
        cfg = replace(cfg, steps=300, warmup_fixed=50, ramp=50, eval_every=50, log_every=50,
                      probe_steps=200, probe_eval_every=50)
    return replace(cfg, **over)


# ---------- ההפסדים ----------

_ANCHORS: dict = {}


def _anchors(device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    key = (str(device), dtype)
    if key not in _ANCHORS:
        _ANCHORS[key] = (LS.anchor_samples(dtype, device), LS.anchor_targets(dtype, device))
    return _ANCHORS[key]


def compute_losses_1a(model, b: T.PairSet, norms: T.Norms, w: float, cfg: Config1A):
    """כמו `train_sanity.compute_losses`, בלי L_reg, ועם L_id, ‏L_tail ו־L_H1 (מפרט סעיף 3)."""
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
    xa, za = _anchors(X.device, X.dtype)
    lid = LS.identity_anchor_loss(model.encode(xa), za)
    zero = Z.new_zeros(())
    rec, comp = rec_i.mean(), comp_i.mean()
    slope_r = slope_c = zero
    rec_t, comp_t = rec, comp
    if cfg.gamma_h1 > 0:
        slope_r, slope_c = LS.slope_loss(X_hat, X), LS.slope_loss(out12, b.x12)
        rec_t, comp_t = rec + cfg.gamma_h1 * slope_r, comp + cfg.gamma_h1 * slope_c
    tail = LS.composition_tail_loss(z2, z1, cfg.tail_nodes) if cfg.lam_tail > 0 else zero
    total = (rec_t + w * (cfg.lam_eq * eq_i.mean() + cfg.lam_comp * comp_t + cfg.lam_tail * tail)
             + cfg.lam_id * lid + cfg.lam_var * var_pen)
    per_pair = rec_i.view(3, B_).mean(0) + w * (cfg.lam_eq * eq_i + cfg.lam_comp * comp_i)
    parts = {k: v.detach() for k, v in (("rec", rec), ("eq", eq_i.mean()), ("comp", comp), ("reg", zero),
                                         ("var", var_pen), ("id", lid), ("tail", tail),
                                         ("slope_rec", slope_r), ("slope_comp", slope_c))}
    parts["p99"] = torch.quantile(per_pair.detach(), 0.99)
    return total, parts


# ---------- מדדי ולידציה (בלי אמת, בלי k ≥ 3) ----------

@torch.no_grad()
def val_type(model, val: T.PairSet, fams_val: np.ndarray, eps: float) -> dict:
    X = torch.cat([val.x1, val.x2])
    y_hat = model.decode(model.encode(X)).double().cpu().numpy()
    fams = np.concatenate([fams_val[0], fams_val[1]])
    return MT.summarize_type(MT.type_stats(X.double().cpu().numpy(), y_hat, eps),
                             MT.chain_groups(fams[None], 1))


@torch.no_grad()
def val_tail(model, val: T.PairSet) -> dict:
    z1, z2 = model.encode(val.x1).double(), model.encode(val.x2).double()
    return {str(n): float(LS.composition_tail_loss(z2, z1, n)) for n in (37, 65)}


@torch.no_grad()
def val_anchor(model, device) -> dict:
    xa, za = _anchors(device, torch.float32)
    z = model.encode(xa)
    return {"L_id": float(LS.identity_anchor_loss(z, za)), "codes": z.double().cpu().tolist()}


def prepare_info() -> dict:
    return json.loads((OUT / "prepare.json").read_text(encoding="utf-8"))


def labels() -> dict:
    return L.load_labels(S4_OUT / "data", S4.ROOT / "results" / "stage_1a" / "data" / "labels.npz")


# ---------- ריצה בודדת ----------

def run_dir(tag: str) -> Path:
    return OUT / "runs" / tag


def is_done(tag: str) -> bool:
    return (run_dir(tag) / "done.json").exists()


def load_hist(tag: str) -> dict:
    return json.loads((run_dir(tag) / "hist.json").read_text(encoding="utf-8"))


def job_train(tag: str, seed: int, overrides: dict) -> None:
    set_precision_policy()
    torch.set_num_threads(1)
    T.compute_losses = compute_losses_1a
    cfg = base_config(**overrides)
    train, val, norms = S4.load_data(S4_OUT)
    net, hist = T.train_one(cfg, seed, train, val, norms, verbose=True)
    at_best, end = V2.val_at_best(hist), hist["val"][-1]
    valx = val.to(cfg.device)
    eps = prepare_info()["eps"]["eps"]
    rec = {"tag": tag, "seed": seed, "overrides": overrides, "config": asdict(cfg),
           "switch_step": hist["switch_step"], "best_step": hist["best_step"], "seconds": hist["seconds"],
           "val": hist["val"], "val_at_best": at_best, "val_end": end,
           "drift": end["eq"] / max(at_best["eq"], 1e-30),
           "energy_val": V2.val_energy(net, valx), "val_type": val_type(net, valx, labels()["val"], eps),
           "val_tail": val_tail(net, valx), "anchor": val_anchor(net, cfg.device),
           "summary": hist["summary"], "params": B.param_counts(net), "precision": precision_report()}
    d = run_dir(tag)
    torch.save({"state_dict": net.state_dict(), "config": asdict(cfg), "seed": seed,
                "best_step": hist["best_step"]}, d / "model.pt")
    (d / "hist.json").write_text(json.dumps(rec), encoding="utf-8")
    (d / "done.json").write_text(json.dumps({"seconds": hist["seconds"]}), encoding="utf-8")
    print(f"done {tag}: best step {hist['best_step']}, val select {at_best['select']:.3e}, "
          f"drift {rec['drift']:.2f}, energy {rec['energy_val']:.3f}, "
          f"C type {rec['val_type']['C']['type_preserved']:.3f}, {hist['seconds']:.0f}s", flush=True)


def job_probe(tag: str, model_tag: str, seed: int) -> None:
    set_precision_policy()
    torch.set_num_threads(1)
    net, ck = S4.load_model(OUT, model_tag, "cuda")
    cfg = base_config(**{k: ck["config"][k] for k in ("lam_tail", "gamma_h1", "tail_nodes")})
    train, val, norms = S4.load_data(S4_OUT)
    probe, info = T3.train_probe(net, train.to("cuda"), val.to("cuda"), norms, cfg, seed)
    d = run_dir(tag)
    torch.save({"state_dict": probe.state_dict(), "info": info, "model_tag": model_tag}, d / "probe.pt")
    (d / "done.json").write_text(json.dumps(info, default=float), encoding="utf-8")


def run_pool(jobs: list[dict], workers: int) -> list[str]:
    """כמו `sprint4.run_pool`, עם המודול הזה. מדלג על מה שכבר הסתיים."""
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
            p = subprocess.Popen([sys.executable, "-m", "stage_a.train_stage1a", *j["argv"]], cwd=S4.ROOT,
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

def _time_steps(n_nodes: int, train: T.PairSet, norms: T.Norms) -> float:
    cfg = base_config(lam_tail=TIMING["lam_tail"], tail_nodes=n_nodes)
    dev = torch.device("cuda")
    torch.manual_seed(0)
    model = T.build_model(cfg).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator().manual_seed(0)
    tr = train.to(dev)
    t0 = 0.0
    for i in range(TIMING["warm"] + TIMING["steps"]):
        if i == TIMING["warm"]:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        idx = torch.randint(len(tr), (cfg.batch,), generator=gen).to(dev)
        total, parts = compute_losses_1a(model, tr.take(idx), norms, 1.0, cfg)
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.clip)
        opt.step()
        torch.stack([parts["rec"], parts["eq"], parts["comp"], parts["p99"]]).tolist()   # הסנכרון של הלולאה
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / TIMING["steps"]


def prepare() -> dict:
    set_precision_policy()
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    lab = labels()
    t4 = np.load(S4_OUT / "data" / "test.npz")
    V64 = C.chebvander(G.UNIFORM64, M.N)
    y = t4["xs"].reshape(-1, 64).astype(np.float64)
    y_truth = (t4["c9"].reshape(-1, M.N + 1) @ V64.T)
    eps = MT.calibrate_eps(y, y_truth)
    fam_all = lab["test"].reshape(-1)
    folds = MT.extrema_count(y, eps["eps"]) > 0
    fold_vs_family = {f: float(folds[fam_all == f].mean()) for f in MT.FAMILIES}
    print(f"eps calibration: {eps}; folding share by family: {fold_vs_family}", flush=True)

    train, val, norms = S4.load_data(S4_OUT)
    times = {"37": [], "65": []}
    for _ in range(TIMING["reps"]):
        for n in (37, 65):
            times[str(n)].append(_time_steps(n, train, norms))
            print(f"  step time n={n}: {times[str(n)][-1] * 1e3:.2f} ms", flush=True)
    t37, t65 = float(np.mean(times["37"])), float(np.mean(times["65"]))
    overhead = (t65 - t37) / t37
    use = 65 if overhead < TIMING["max_overhead"] else 37

    c5, _ = S4.load_model(S4_OUT, C5_TAGS["0"], "cuda")
    valx = val.to("cuda")
    vt = val_tail(c5, valx)
    rel_err = abs(vt["37"] - vt["65"]) / max(vt["65"], 1e-30)
    ref = {"val_type": val_type(c5, valx, lab["val"], eps["eps"]), "energy_val": V2.val_energy(c5, valx),
           "val_tail": vt, "anchor": val_anchor(c5, "cuda")}
    info = {"eps": eps, "folding_share_by_family": fold_vs_family,
            "timing": {**TIMING, "seconds_per_step": times, "t37": t37, "t65": t65, "overhead": overhead,
                       "tail_nodes": use, "c5_val_tail_rel_err_37_vs_65": rel_err},
            "c5_seed0_reference": ref, "admissibility": {"energy_min": ENERGY_MIN,
                                                          "c_type_min": ref["val_type"]["C"]["type_preserved"]},
            "precision": precision_report(), "seconds": time.time() - t0}
    (OUT / "prepare.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"timing: t37 {t37 * 1e3:.2f} ms, t65 {t65 * 1e3:.2f} ms, overhead {overhead:+.1%} -> n_nodes={use}; "
          f"c5 val tail 37 vs 65 rel err {rel_err:.2e}; c5 val C type {ref['val_type']['C']['type_preserved']:.3f}",
          flush=True)
    return info


# ---------- HPO ----------

def hpo_tag(model: str, ci: int) -> str:
    return f"hpo/{model}/c{ci}/s0"


def _row(tag: str, params: dict) -> dict:
    h = load_hist(tag)
    return {"tag": tag, **params, "select": h["val_at_best"]["select"], "energy_val": h["energy_val"],
            "c_type": h["val_type"]["C"]["type_preserved"], "drift": h["drift"], "best_step": h["best_step"],
            "val_tail_65": h["val_tail"]["65"], "L_id": h["anchor"]["L_id"]}


def select(rows: list[dict], key: str) -> dict:
    """כשירות (אנרגיה ≥ 0.15, שימור סוג ב־C ≥ c5), ואז ה־select הנמוך; בשוויון, הפרמטר הקטן."""
    adm = prepare_info()["admissibility"]
    for r in rows:
        r["admissible"] = bool(r["energy_val"] >= adm["energy_min"] and r["c_type"] >= adm["c_type_min"])
    pool = [r for r in rows if r["admissible"]]
    best = min(pool or rows, key=lambda r: (r["select"], r[key]))
    return {"chosen": best, "any_admissible": bool(pool), "rows": rows, "admissibility": adm}


def hpo1(workers: int) -> dict:
    nodes = prepare_info()["timing"]["tail_nodes"]
    jobs = [train_job(hpo_tag("m1", i), 0, {**g, "tail_nodes": nodes}) for i, g in enumerate(M1_GRID)]
    if run_pool(jobs, workers):
        raise SystemExit("hpo1 failed")
    sel = select([_row(j["tag"], M1_GRID[i]) for i, j in enumerate(jobs)], "lam_tail")
    (OUT / "hpo1_selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    print(f"M1 choice: {sel['chosen']['tag']} lam_tail={sel['chosen']['lam_tail']} "
          f"(any admissible: {sel['any_admissible']})", flush=True)
    return sel


def m2_grid() -> list[dict]:
    lam = json.loads((OUT / "hpo1_selection.json").read_text(encoding="utf-8"))["chosen"]["lam_tail"]
    return [{"lam_tail": lam, "gamma_h1": g} for g in M2_GAMMAS]


def hpo2(workers: int) -> dict:
    nodes = prepare_info()["timing"]["tail_nodes"]
    grid = m2_grid()
    jobs = [train_job(hpo_tag("m2", i), 0, {**g, "tail_nodes": nodes}) for i, g in enumerate(grid)]
    if run_pool(jobs, workers):
        raise SystemExit("hpo2 failed")
    sel = select([_row(j["tag"], grid[i]) for i, j in enumerate(jobs)], "gamma_h1")
    (OUT / "hpo2_selection.json").write_text(json.dumps(sel, indent=1), encoding="utf-8")
    print(f"M2 choice: {sel['chosen']['tag']} gamma_h1={sel['chosen']['gamma_h1']} "
          f"(any admissible: {sel['any_admissible']})", flush=True)
    return sel


# ---------- הריצה הראשית ----------

def manifest() -> dict:
    out = {}
    for m, f in (("m1", "hpo1_selection.json"), ("m2", "hpo2_selection.json")):
        ch = json.loads((OUT / f).read_text(encoding="utf-8"))["chosen"]
        over = {k: ch[k] for k in ("lam_tail", "gamma_h1") if k in ch}
        out[m] = {"overrides": {**over, "tail_nodes": prepare_info()["timing"]["tail_nodes"]},
                  "tags": {"0": ch["tag"], "1": f"main/{m}/s1"}}
    return out


def main_runs(workers: int) -> None:
    man = manifest()
    (OUT / "main_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    jobs = [train_job(man[m]["tags"]["1"], 1, man[m]["overrides"]) for m in ("m1", "m2")]
    if run_pool(jobs, workers):
        raise SystemExit("main failed")
    probes = [{"tag": f"probes/{m}/s{s}",
               "argv": ["probe", "--tag", f"probes/{m}/s{s}", "--model-tag", man[m]["tags"][str(s)], "--seed", str(s)]}
              for m in ("m1", "m2") for s in (0, 1)]
    if run_pool(probes, workers):
        raise SystemExit("probes failed")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "hpo1", "hpo2", "main", "job", "probe"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--tag")
    ap.add_argument("--model-tag")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overrides", default="{}")
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        prepare()
    elif a.cmd == "hpo1":
        hpo1(a.workers)
    elif a.cmd == "hpo2":
        hpo2(a.workers)
    elif a.cmd == "main":
        main_runs(a.workers)
    elif a.cmd == "job":
        job_train(a.tag, a.seed, json.loads(a.overrides))
    elif a.cmd == "probe":
        job_probe(a.tag, a.model_tag, a.seed)


if __name__ == "__main__":
    main()
