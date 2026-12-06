"""בדיקות למחולל הדאטה של ספרינט 2."""
import numpy as np
import pytest

from stage_a import data_gen as G


@pytest.fixture(scope="module")
def bank():
    b, stats = G.make_bank(1000, eps1=1e-3, seed=0)
    return b, stats


def test_seed_determinism():
    b1, _ = G.make_bank(200, seed=3)
    b2, _ = G.make_bank(200, seed=3)
    assert np.array_equal(b1.theta, b2.theta)
    assert np.array_equal(b1.coef, b2.coef)
    assert np.array_equal(b1.family, b2.family)


def test_strata_exact_counts(bank):
    b, stats = bank
    counts = {f: int(np.sum(b.family == f)) for f in "ABCD"}
    assert counts == {"A": 250, "B": 200, "C": 300, "D": 250}
    for f in "ABCD":
        assert stats[f]["accepted"] == counts[f]
        assert 0.0 <= stats[f]["rejection_rate"] < 1.0
    bank_c, chain_idx, _ = G.make_chains(50, k_max=4, seed=1)
    assert chain_idx.shape == (50, 4)
    assert np.array_equal(np.sort(chain_idx.ravel()), np.arange(200))


def test_flags(bank):
    b, _ = bank
    assert not b.injective[b.family == "C"].any()
    assert b.injective[b.family != "C"].all()
    assert not b.surjective.any()


def test_range_and_scale(bank):
    b, _ = bank
    assert (b.s >= 0.75).all() and (b.s <= 0.90).all()
    idx = np.arange(len(b.s))
    vals = b.evaluate(idx, np.broadcast_to(G.DENSE, (len(idx), G.DENSE.size)))
    assert np.allclose(vals.max(1), b.s, atol=1e-12)
    assert np.allclose(vals.min(1), -b.s, atol=1e-12)


def test_tail_and_convergence(bank):
    b, _ = bank
    assert (b.tail8 <= 1e-3).all()
    assert (b.conv_tail < 1e-13).all()
    idx = np.arange(len(b.s))
    vals = b.evaluate(idx, np.broadcast_to(G.DENSE, (len(idx), G.DENSE.size)))
    recon = b.coef @ G.TV_DENSE[:, : b.coef.shape[1]].T
    assert np.abs(vals - recon).max() <= 1e-12


def test_odd_symmetry_broken(bank):
    b, _ = bank
    c = np.abs(b.coef)
    even_share = c[:, 2::2].sum(1) / c[:, 1:].sum(1)
    for fam in "ACD":
        share = even_share[b.family == fam].mean()
        print(f"\nfamily {fam}: mean even-coefficient share {share:.3f}")
        assert share > 0.05


def test_rejection_cap_raises():
    with pytest.raises(RuntimeError, match="family"):
        G.make_bank(20, eps1=1e-12, seed=0, max_tries=5)
