"""Local checks for the K1 repair gate. No cluster and no poke-engine."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decide import pair_tv
from k1_public import (
    belief_move_ids, force_trapped_for, lead_weight, obs_token, parse_public, patch_own_slot,
    public_slots, scaled_hp, score_revealed, wish_heal,
)
from repair_decide import (
    ECE_MAX, N_INV, N_POST, N_POST_MONS, NLL_WORSE, TV_MAX, aligned_tv, ece, fingerprint_mass,
    joint_verdict, max_pair_tv, mix_ys, mode_call, nll, invariant_verdict, posterior_verdict,
)


def test_lead_weight_matches_posterior_formula():
    assert lead_weight(100, 40, True, 0.01) == 41
    assert lead_weight(100, 40, False, 0.01) == 61


def test_belief_moves_come_from_the_hypothesis_only():
    assert belief_move_ids(["Earthquake", "earthquake", "Tackle", "Growl", "Surf"]) == [
        "earthquake", "tackle", "growl", "surf"]


def test_parse_public_ignores_the_other_side_and_from_moves():
    log = [
        ["", "poke", "p1", "Pikachu, L80"],
        ["", "switch", "p1a: Pikachu", "Pikachu, L80"],
        ["", "move", "p1a: Pikachu", "Thunderbolt", "p2a: Garchomp"],
        ["", "move", "p1a: Pikachu", "Hidden Power", "[from] Magic Bounce"],
        ["", "move", "p2a: Garchomp", "Earthquake", "p1a: Pikachu"],
        ["", "-ability", "p1a: Pikachu", "Static"],
        ["", "-ability", "p1a: Pikachu", "Trace"],
        ["", "-terastallize", "p1a: Pikachu", "Electric"],
    ]
    view = parse_public(log, "p1")
    assert view.preview == [("pikachu", 80)]
    mon = view.by_key["p1: Pikachu"]
    assert mon.moves == ("thunderbolt",)
    assert "earthquake" not in mon.moves
    assert "hiddenpower" not in mon.moves
    assert mon.ability == "static"
    assert mon.tera == "electric"


def test_public_slots_do_not_read_the_request_set():
    class Guard:
        species = "pikachu"
        level = 80
        fainted = False

        def __getattr__(self, name):
            raise AssertionError(f"read {name}")

    class Battle:
        player_role = "p1"
        team = {"p1: Pikachu": Guard()}
        _replay_data = [
            ["", "poke", "p1", "Pikachu, L80"],
            ["", "move", "p1a: Pikachu", "Thunderbolt", "p2a: X"],
        ]

    slots = public_slots(Battle())
    assert len(slots) == 1
    assert slots[0].public.moves == ("thunderbolt",)
    assert slots[0].species == "pikachu"


def test_missing_poke_uses_species_and_level_only():
    class Guard:
        species = "pikachu"
        level = 80
        fainted = False

        def __getattr__(self, name):
            raise AssertionError(f"read {name}")

    class Battle:
        player_role = "p1"
        team = {"p1: Pikachu": Guard()}
        _replay_data = []

    slots = public_slots(Battle())
    assert len(slots) == 1
    assert slots[0].species == "pikachu"
    assert slots[0].level == 80
    assert slots[0].public.moves == ()


def test_patch_replaces_private_move_ids():
    cols = {"item_known": 0, "item_none": 1, "ability_known": 2, "n_moves_known": 3}
    obs = {
        "moves": np.full((2, 8), 99, np.int16),
        "move_p": np.ones((2, 8), np.float32),
        "move_type": np.full((2, 8), 7, np.int16),
        "move_num": np.ones((2, 8, 3), np.float32),
        "item": np.full((2, 4), 99, np.int16),
        "item_p": np.ones((2, 4), np.float32),
        "ability": np.full((2, 4), 99, np.int16),
        "ability_p": np.ones((2, 4), np.float32),
        "tera": np.full((2,), 99, np.int16),
        "tera_p": np.ones((2, 6), np.float32),
        "stats": np.full((2, 6), 99, np.float32),
        "mon_num": np.zeros((2, 4), np.float32),
    }
    before = obs_token(obs)
    patch_own_slot(
        obs, 0, cols, move_ids=[3, 4], move_types=[1, 2], ability=5, item=0, item_none=1.0,
        tera=2, stats=[100, 80, 70, 60, 50, 40],
    )
    assert obs_token(obs) != before
    assert list(obs["moves"][0, :4]) == [3, 4, 0, 0]
    assert list(obs["moves"][1]) == [99] * 8
    assert list(obs["item"][0]) == [0, 0, 0, 0]
    assert list(obs["ability"][0]) == [5, 0, 0, 0]
    assert int(obs["tera"][0]) == 2
    assert obs["tera_p"][0, 2] == 1.0
    assert list(obs["stats"][1]) == [99] * 6
    assert obs["mon_num"][0, cols["n_moves_known"]] == 0.5
    assert obs["mon_num"][0, cols["item_none"]] == 1.0


def test_belief_reads_pre_permutation_physical():
    src = (Path(__file__).resolve().parent / "k1_repair.py").read_text()
    body = src.split("def belief_pokemon", 1)[1].split("\ndef rebuild", 1)[0]
    mat = src.split("def materialize", 1)[1].split("\ndef _request_tera", 1)[0]
    assert "engine_mon" not in body
    assert 'phys["hp"]' in body and 'phys["terastallized"]' in body
    assert "mon.hp" not in mat and "mon.terastallized" not in mat
    reb = src.split("def rebuild", 1)[1].split("\ndef public_trap_names", 1)[0]
    assert "s1.force_trapped" not in reb and "s1.substitute_health" not in reb and "s1.wish" not in reb
    assert "pending" in src.split("async def run_posterior", 1)[1].split("async def run_invariance", 1)[0]
    assert "phys[i]" in src.split("def repaired_reply", 1)[1].split("\ndef _solve", 1)[0]


def test_self_check_attaches_v2_before_v3leaf():
    src = (Path(__file__).resolve().parent / "k1_repair.py").read_text()
    body = src.split("async def self_check", 1)[1].split("\ndef _truth_parts", 1)[0]
    assert body.index('ST.setup("gen9randombattle")') < body.index("import v3leaf")
    main = src.split("async def amain", 1)[1]
    assert main.index('ST.setup("gen9randombattle")') < main.index("run_posterior")
    assert main.index('ST.setup("gen9randombattle")') < main.index("run_invariance")


def test_trap_wish_and_substitute_use_the_hypothesis():
    assert wish_heal(0, 201) == 0
    assert wish_heal(1, 201) == 100
    assert scaled_hp(50, 200, 180) == 45
    assert scaled_hp(0, 200, 180) == 0
    assert force_trapped_for("shedshell", "static", ("normal",), "shadowtag", ["trapped"]) is False
    assert force_trapped_for("leftovers", "static", ("ghost",), "shadowtag", ["ingrain"]) is False
    assert force_trapped_for("leftovers", "static", ("normal",), "shadowtag", []) is True
    assert force_trapped_for("leftovers", "shadowtag", ("normal",), "shadowtag", []) is False
    assert force_trapped_for("leftovers", "static", ("steel",), "magnetpull", []) is True
    assert force_trapped_for("leftovers", "static", ("ghost", "steel"), "magnetpull", []) is False
    assert force_trapped_for("leftovers", "static", ("flying",), "arenatrap", []) is False
    assert force_trapped_for("ironball", "static", ("flying",), "arenatrap", []) is True
    assert force_trapped_for("airballoon", "levitate", ("normal",), "arenatrap", []) is False
    assert force_trapped_for("leftovers", "static", ("normal",), "roughskin", ["noretreat"]) is True
    assert force_trapped_for("leftovers", "static", ("water",), "roughskin", []) is False


def test_aligned_tv_uses_world_index():
    y = np.array([1.0, 0.0])
    cols = ["a", "b"]
    same_y = {0: y, 1: y}
    same_c = {0: cols, 1: cols}
    assert aligned_tv(same_y, same_c, same_y, same_c, pair_tv) == 0.0
    # Same count, different opponent worlds.
    assert aligned_tv(same_y, same_c, {0: y, 2: y}, {0: cols, 2: cols}, pair_tv) == 1.0
    assert aligned_tv({0: y}, {0: cols}, {0: y}, {0: cols}, pair_tv) == 1.0


def test_mix_and_tv():
    y, names = mix_ys([(np.array([1.0, 0.0]), ["a", "b"]), (np.array([1.0, 0.0]), ["b", "a"])])
    assert names == ["a", "b"]
    assert np.allclose(y, [0.5, 0.5])
    assert max_pair_tv([y], [names], [y], [names], pair_tv) <= 1e-12
    assert max_pair_tv([y], [names], [], [], pair_tv) == 1.0


def test_mass_mode_nll_ece():
    fps = ["yes", "no"]
    assert fingerprint_mass([1, 3], fps, "no") == 0.75
    p, correct, conf = mode_call([1, 3], fps, "no")
    assert p == 0.75 and correct and conf == 0.75
    assert nll(1.0) == 0.0
    assert abs(nll(0.0) - nll(1e-12)) < 1e-9
    assert abs(ece([(0.95, True)] * 10) - 0.05) < 1e-12


def test_invariant_verdict_boundaries():
    good = [{"max_tv": TV_MAX, "n_private": 1} for _ in range(N_INV)]
    assert invariant_verdict(good, 0)["decision"] == "PASS"
    bad = list(good)
    bad[0] = {"max_tv": TV_MAX + 1e-9, "n_private": 1}
    assert invariant_verdict(bad, 0)["decision"] == "KILL"
    assert invariant_verdict(good[:10], 0)["decision"] == "FAILED"


def test_posterior_verdict_boundaries():
    base = posterior_verdict(N_POST, 0, N_POST_MONS, 1.0, 1.0, 0.0)
    assert base["decision"] == "PASS"
    worse = posterior_verdict(N_POST, 0, N_POST_MONS, 1.0 * (1 + NLL_WORSE) + 1e-6, 1.0, 0.0)
    assert worse["decision"] == "KILL"
    edge = posterior_verdict(N_POST, 0, N_POST_MONS, 1.0 * (1 + NLL_WORSE), 1.0, ECE_MAX)
    assert edge["decision"] == "PASS"
    ece_bad = posterior_verdict(N_POST, 0, N_POST_MONS, 1.0, 1.0, ECE_MAX + 1e-6)
    assert ece_bad["decision"] == "KILL"
    short = posterior_verdict(N_POST, 0, N_POST_MONS - 1, 1.0, 1.0, 0.0)
    assert short["decision"] == "FAILED"
    perfect = posterior_verdict(N_POST, 0, N_POST_MONS, 0.0, 0.0, 0.0)
    assert perfect["decision"] == "PASS"
    leaked = posterior_verdict(N_POST, 0, N_POST_MONS, 0.1, 0.0, 0.0)
    assert leaked["decision"] == "KILL"


def test_joint():
    inv = invariant_verdict([{"max_tv": 0.0, "n_private": 1} for _ in range(N_INV)], 0)
    post = posterior_verdict(N_POST, 0, N_POST_MONS, 1.0, 1.0, 0.0)
    assert joint_verdict(inv, post)["decision"] == "PASS"
    post_kill = posterior_verdict(N_POST, 0, N_POST_MONS, 2.0, 1.0, 0.0)
    assert joint_verdict(inv, post_kill)["decision"] == "KILL"
    inv_fail = invariant_verdict([], 0)
    assert joint_verdict(inv_fail, post)["decision"] == "FAILED"


def test_score_revealed():
    assert not score_revealed((), None, None, False)
    assert score_revealed((), None, None, True)
    assert score_revealed(("tackle",), None, None, False)


def test_driver_pins_match_sources():
    import hashlib
    import re
    root = Path(__file__).resolve().parent
    text = (root / "run-repair.sh").read_text()
    pins = dict(re.findall(r"^([A-Z_]+_MD5)=([0-9a-f]{32})$", text, re.M))
    files = {
        "PRE_MD5": "K1-REPAIR-PREREG.md",
        "REPAIR_DECIDE_MD5": "repair_decide.py",
        "PUBLIC_MD5": "k1_public.py",
        "REPAIR_MD5": "k1_repair.py",
        "AUDIT_MD5": "k1_audit.py",
        "DECIDE_MD5": "decide.py",
    }
    for key, name in files.items():
        got = hashlib.md5((root / name).read_bytes()).hexdigest()
        assert pins[key] == got, (key, pins[key], got)


def test_constants_are_in_the_prereg():
    text = Path(__file__).with_name("K1-REPAIR-PREREG.md").read_text()
    for token in ("8281207", "8281208", "1e-6", "2000", "400", "0.01", "0.02", "Z = 4"):
        assert token in text, token
    assert N_INV == 400 and N_POST == 2000 and TV_MAX == 1e-6
    assert NLL_WORSE == 0.01 and ECE_MAX == 0.02 and N_POST_MONS == 1000


if __name__ == "__main__":
    for fn in (
        test_lead_weight_matches_posterior_formula,
        test_belief_moves_come_from_the_hypothesis_only,
        test_parse_public_ignores_the_other_side_and_from_moves,
        test_public_slots_do_not_read_the_request_set,
        test_missing_poke_uses_species_and_level_only,
        test_patch_replaces_private_move_ids,
        test_belief_reads_pre_permutation_physical,
        test_self_check_attaches_v2_before_v3leaf,
        test_trap_wish_and_substitute_use_the_hypothesis,
        test_aligned_tv_uses_world_index,
        test_mix_and_tv,
        test_mass_mode_nll_ece,
        test_invariant_verdict_boundaries,
        test_posterior_verdict_boundaries,
        test_joint,
        test_score_revealed,
        test_driver_pins_match_sources,
        test_constants_are_in_the_prereg,
    ):
        fn()
    print("ok")
