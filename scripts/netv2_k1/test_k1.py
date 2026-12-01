"""Local checks for K1 decide + fingerprint helpers. No cluster, no poke-engine."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decide import pair_tv, verdict, N_MIN, PRIVATE_MIN, TV_LEVEL, TV_SHARE, FLIP_SHARE


def test_pair_tv():
    assert abs(pair_tv([0.5, 0.5], [0.5, 0.5], ["a", "b"], ["a", "b"])) < 1e-12
    assert abs(pair_tv([1.0, 0.0], [0.0, 1.0], ["a", "b"], ["a", "b"]) - 1.0) < 1e-12
    assert pair_tv([1.0], [1.0], ["a"], ["b"]) == 1.0
    # name alignment: same mixture, different column order → TV 0
    assert abs(pair_tv([0.8, 0.2], [0.2, 0.8], ["a", "b"], ["b", "a"])) < 1e-12
    assert abs(pair_tv([1.0, 0.0], [0.0, 1.0], ["a", "b"], ["b", "a"])) < 1e-12
    # different mixture after aligning names → TV 1
    assert abs(pair_tv([1.0, 0.0], [1.0, 0.0], ["a", "b"], ["b", "a"]) - 1.0) < 1e-12


def test_verdict_gates():
    good = [{"tv": 0.2, "flip": True, "n_private": 2} for _ in range(40)]
    good += [{"tv": 0.0, "flip": False, "n_private": 2} for _ in range(N_MIN - 40)]
    assert verdict(good, 0)["decision"] == "PASS"
    quiet = [{"tv": 0.0, "flip": False, "n_private": 2} for _ in range(N_MIN)]
    assert verdict(quiet, 0)["decision"] == "KILL"
    assert verdict(good[:10], 0)["decision"] == "FAILED"
    no_priv = [{"tv": 0.2, "flip": True, "n_private": 0} for _ in range(N_MIN)]
    v = verdict(no_priv, 0)
    assert v["decision"] == "FAILED"
    assert "private" in v["reasons"][0]


def test_fingerprint_case_and_order():
    def norm(s):
        return "".join(c for c in s.lower() if c.isalnum())

    def fp(moves, ability, item, tera):
        mv = frozenset(norm(m) for m in moves)
        it = norm(item or "")
        if it in ("none", "unknownitem", ""):
            it = ""
        return (mv, norm(ability or ""), it, norm(tera or ""))

    a = fp(["FACADE", "QUICKATTACK", "SWORDSDANCE", "KNOCKOFF"], "TOXICBOOST", "TOXICORB", "NORMAL")
    b = fp(["knockoff", "swordsdance", "facade", "quickattack"], "toxicboost", "toxicorb", "normal")
    c = fp(["closecombat", "facade", "knockoff", "swordsdance"], "toxicboost", "toxicorb", "normal")
    assert a == b
    assert a != c
    assert fp(["x"], "a", "UNKNOWNITEM", "t") == fp(["x"], "a", "none", "t")


def test_uppercase_species_must_be_normed():
    def norm(s):
        return "".join(c for c in s.lower() if c.isalnum())

    assert norm("ZANGOOSE") == "zangoose"
    assert norm("PALKIAORIGIN") == "palkiaorigin"
    assert norm("ZANGOOSE") != "ZANGOOSE"


def test_thresholds_match_prereg_intent():
    assert N_MIN == 400 and PRIVATE_MIN == 100
    assert TV_LEVEL == 0.05 and TV_SHARE == 0.05 and FLIP_SHARE == 0.03
    assert int(N_MIN * TV_SHARE) == 20
    assert int(N_MIN * FLIP_SHARE) == 12


def test_match_indices():
    from k1_audit import match_indices
    assert match_indices([1, None, 3, 4], [1, 2, None, 4]) == [0, 3]
    assert match_indices([None, None], [1, 2]) == []
    assert match_indices([1, 2], [1, 2]) == [0, 1]


def test_payoff_mats_pairing():
    """Matched indices keep holes; unpaired drops must not shift neighbors."""
    from k1_audit import match_indices
    base = ["b0", None, "b2", "b3"]
    alt = ["a0", "a1", None, "a3"]
    both = match_indices(base, alt)
    assert both == [0, 3]
    assert [base[i] for i in both] == ["b0", "b3"]
    assert [alt[i] for i in both] == ["a0", "a3"]






def test_claim_record_skips_duplicate_id():
    from k1_audit import claim_record
    seen = set()
    assert claim_record(seen, "battle-1")
    assert not claim_record(seen, "battle-1")
    assert claim_record(seen, "battle-2")
    assert seen == {"battle-1", "battle-2"}


def test_kept_pp_reuses_known_move():
    from k1_audit import _kept_pp

    class Mv:
        def __init__(self, id, pp):
            self.id, self.pp = id, pp

    moves = [Mv("Swords Dance", 3), Mv("facade", 8)]
    assert _kept_pp(moves, "swordsdance") == 3
    assert _kept_pp(moves, "FACADE") == 8
    assert _kept_pp(moves, "knockoff") == 16

def test_payoff_mats_rejects_leaf_miscount():
    from k1_audit import payoff_mats
    try:
        payoff_mats([{"obs": None, "n_leaves": 2, "cells": [], "cols": []}], None, None)
    except RuntimeError as e:
        assert "n_leaves" in str(e)
    else:
        raise AssertionError("expected leaf miscount to fail")
    obs = {"win": __import__("numpy").zeros((1, 1))}
    try:
        payoff_mats([{"obs": obs, "n_leaves": 3, "cells": [[]], "cols": []}], None, None)
    except RuntimeError as e:
        assert "obs rows" in str(e)
    else:
        raise AssertionError("expected obs row mismatch to fail")


def test_forbidden_gpu_names():
    import re
    pat = re.compile(r"\bA[34]0\b")
    assert pat.search("NVIDIA A30")
    assert pat.search("NVIDIA A40")
    assert pat.search("NVIDIA A30-SXM4-24GB")
    assert not pat.search("NVIDIA RTX A4000")
    assert not pat.search("NVIDIA RTX A3000")
    assert not pat.search("")

if __name__ == "__main__":
    test_pair_tv()
    test_verdict_gates()
    test_fingerprint_case_and_order()
    test_uppercase_species_must_be_normed()
    test_thresholds_match_prereg_intent()
    test_match_indices()
    test_payoff_mats_pairing()
    test_claim_record_skips_duplicate_id()
    test_kept_pp_reuses_known_move()
    test_payoff_mats_rejects_leaf_miscount()
    test_forbidden_gpu_names()
    print("ok")
