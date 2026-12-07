"""בדיקות לסטטיסטיקה ולמדדים של ספרינט 4: Holm, Wilcoxon מזווג, הסיווג, האופק והשליפה."""
import numpy as np
import torch

from stage_a import eval_sprint4 as EV


def test_holm_matches_definition():
    p = [0.01, 0.04, 0.03, 0.005]
    # ממוינים: 0.005·4 = 0.02, 0.01·3 = 0.03, 0.03·2 = 0.06, 0.04·1 = 0.04 → מונוטוני: 0.06
    assert np.allclose(EV.holm(p), [0.03, 0.06, 0.06, 0.02])
    assert EV.holm([0.9, 0.8]) == [1.0, 1.0]


def test_paired_wilcoxon_exact_and_effect():
    c = np.array([1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10]) * 1e-3
    b = c * np.linspace(1.5, 2.5, 10)                      # היריב גרוע יותר בכל הזרעים
    r = EV.paired(b, c, log=True)
    assert r["method"] == "exact" and abs(r["p"] - 2 / 1024) < 1e-12
    assert r["cheb_better"] == 10 and 1.5 < r["ratio"] < 2.5
    assert r["ratio_ci"][0] <= r["ratio"] <= r["ratio_ci"][1]
    h = EV.paired(np.array([0.9] * 10), np.array([0.8] * 10), log=False, lower_better=False)
    assert h["cheb_better"] == 0 and h["median_d"] > 0      # ב־H@1 גבוה = טוב


def test_classify_rules():
    near = {"median_d": 0.01, "ratio_ci": [0.9, 1.1]}
    assert EV.classify(0.2, near) == "tie"
    assert EV.classify(0.2, {"median_d": 0.3, "ratio_ci": [0.9, 1.6]}) == "inconclusive"
    assert EV.classify(0.01, {"median_d": 0.3, "ratio_ci": [1.2, 1.6]}) == "win"
    assert EV.classify(0.01, {"median_d": -0.3, "ratio_ci": [0.6, 0.8]}) == "loss"


def test_horizon_is_contiguous():
    assert EV.horizon({1: 1e-3, 2: 5e-3, 3: 2e-2, 4: 1e-3, 5: 1e-3, 6: 1e-3}) == 2
    assert EV.horizon({k: 1e-4 for k in EV.KS}) == 6
    assert EV.horizon({k: 0.5 for k in EV.KS}) == 0


def test_retrieval_ranks():
    cand = torch.eye(4)
    assert EV._retrieval(cand.clone(), cand) == {"H@1": 1.0, "MRR": 1.0, "rank_p50": 1.0}
    pred = cand[[1, 0, 2, 3]]                              # שתי השורות הראשונות מוחלפות: דירוג 2
    r = EV._retrieval(pred, cand)
    assert r["H@1"] == 0.5 and abs(r["MRR"] - (0.5 + 0.5 + 1 + 1) / 4) < 1e-12
