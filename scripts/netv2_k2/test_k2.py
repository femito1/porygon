"""Local checks for the K2 projection and the pre-registered decision. No cluster, no checkpoint."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decide import full_batch_count, verdict
from project import SRHT, fwht


def test_fwht_roundtrip():
    rng = np.random.default_rng(0)
    x = rng.normal(size=16)
    y = fwht(fwht(x))
    assert np.allclose(y, 16 * x)


def test_projection_preserves_scale_and_identity():
    rng = np.random.default_rng(1)
    p = SRHT(n_params=5000, dim=1024, seed=8281101)
    ratios = []
    for _ in range(30):
        g = rng.normal(size=5000)
        z = p.apply(g)
        assert z.shape == (1024,)
        ratios.append(float(np.dot(z, z) / np.dot(g, g)))
        assert np.allclose(p.apply(g), z)
    mean = float(np.mean(ratios))
    assert 0.85 <= mean <= 1.15, mean
    g = rng.normal(size=5000)
    z = p.apply(g)
    assert abs(float(np.dot(z, z) / (np.linalg.norm(z) * np.linalg.norm(z))) - 1) < 1e-9


def test_batch_geometry():
    assert full_batch_count(40960, 4096) == 10
    assert full_batch_count(40960, 8192) == 5
    assert full_batch_count(40960, 16384) == 2
    assert full_batch_count(40960, 32768) == 1
    assert 40960 - 2 * 16384 == 8192
    assert 40960 - 32768 == 8192


def _rollouts(n, mse, norm, pair, cross):
    rolls = []
    pairs_left = {4096: 16, 8192: 16}
    for i in range(n):
        ro = {}
        for b in (4096, 8192, 16384, 32768):
            pc = []
            if b in pairs_left and i == 0:
                pc = [pair[b]] * pairs_left[b]
            ro[str(b)] = {"mse": [mse[b]], "tot_norm": [norm[b]], "pair_cos": pc}
        rolls.append(ro)
    return {"rollouts": rolls, "ref_norms": [1.0] * n, "cross_pair_cos_32768": [cross] * 15}


def test_pass_8192_only():
    # 4096 MSE 4, 8192 MSE 2 -> ratio 2 >= 1.87. 32768 MSE 1.2 -> ratio 3.33 < 4.4.
    v = verdict(_rollouts(
        8,
        mse={4096: 4.0, 8192: 2.0, 16384: 1.5, 32768: 1.2},
        norm={4096: 1.25, 8192: 0.90, 16384: 0.7, 32768: 0.4},
        pair={4096: 0.01, 8192: 0.02},
        cross=0.01,
    ))
    assert v["decision"] == "PASS-8192", v


def test_pass_32768_when_it_is_the_cleaner_arm():
    v = verdict(_rollouts(
        8,
        mse={4096: 4.0, 8192: 2.0, 16384: 1.0, 32768: 0.5},
        norm={4096: 1.25, 8192: 0.90, 16384: 0.55, 32768: 0.40},
        pair={4096: 0.01, 8192: 0.02},
        cross=0.04,
    ))
    assert v["decision"] == "PASS-32768", v


def test_both_pass_but_8192_wins_when_32768_clips_more():
    # 32768 cosine is higher, but every 32768 batch is still clipped and 8192 is not.
    v = verdict(_rollouts(
        8,
        mse={4096: 4.0, 8192: 2.0, 16384: 1.0, 32768: 0.5},
        norm={4096: 1.25, 8192: 0.40, 16384: 0.4, 32768: 0.70},
        pair={4096: 0.01, 8192: 0.02},
        cross=0.05,
    ))
    assert v["decision"] == "PASS-8192", v
    assert v["pass_8192"] and v["pass_32768"]


def test_kill_when_neither_arm_clears():
    v = verdict(_rollouts(
        8,
        mse={4096: 4.0, 8192: 3.9, 16384: 3.8, 32768: 3.7},
        norm={4096: 1.25, 8192: 1.20, 16384: 1.1, 32768: 1.0},
        pair={4096: 0.01, 8192: 0.011},
        cross=0.012,
    ))
    assert v["decision"] == "KILL", v


def test_failed_when_the_sample_is_short():
    v = verdict(_rollouts(
        5,
        mse={4096: 4.0, 8192: 2.0, 16384: 1.0, 32768: 0.5},
        norm={4096: 1.25, 8192: 0.9, 16384: 0.5, 32768: 0.4},
        pair={4096: 0.01, 8192: 0.02},
        cross=0.04,
    ))
    assert v["decision"] == "FAILED", v


if __name__ == "__main__":
    test_fwht_roundtrip()
    test_projection_preserves_scale_and_identity()
    test_batch_geometry()
    test_pass_8192_only()
    test_pass_32768_when_it_is_the_cleaner_arm()
    test_both_pass_but_8192_wins_when_32768_clips_more()
    test_kill_when_neither_arm_clears()
    test_failed_when_the_sample_is_short()
    print("ok")
