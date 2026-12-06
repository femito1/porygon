"""Fixture tests for opt-in dense hidden-Tera auxiliary target supervision (Python + Node)."""

import inspect
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from porygon.v2.encoder import aux_targets
from porygon.v2.spec import KM, TYPE_ID, fields


def _mon(species, *, item="leftovers", ability="intimidate", tera_type=None, moves=(), active=False):
    return SimpleNamespace(
        species=species,
        base_species=species,
        item=item,
        ability=ability,
        tera_type=tera_type,
        moves={m: SimpleNamespace(id=m) for m in moves},
        active=active,
    )


def _obs(gen=9):
    return {k: np.zeros(sh, dt) for k, (sh, dt) in fields(gen).items()}


def _battle(gen, opponent_team, *, last_request=None):
    return SimpleNamespace(gen=gen, opponent_team=opponent_team, last_request=last_request)


def _opp_battle(gen, team, *, last_request=None):
    return SimpleNamespace(
        gen=gen, team=team, last_request=last_request, wait=True, _wait=True, active_pokemon=None,
        trapped=True, available_switches=[], available_moves=[], force_switch=False,
        can_tera=False, can_mega_evolve=False, can_dynamax=False, can_z_move=False,
    )


def test_keyword_only_and_default_off():
    sig = inspect.signature(aux_targets)
    p = sig.parameters["dense_tera_targets"]
    assert p.kind is inspect.Parameter.KEYWORD_ONLY
    assert p.default is False

    obs = _obs(9)
    b = _battle(9, {"p2: Garchomp": _mon("garchomp", active=True), "p2: Rotom": _mon("rotomwash")})
    opp = _opp_battle(
        9,
        {"p2: Garchomp": _mon("garchomp", tera_type="water"), "p2: Rotom": _mon("rotomwash", tera_type=None)},
        last_request={"side": {"pokemon": [
            {"ident": "p2: Garchomp", "teraType": "Fire"},
            {"ident": "p2: Rotom", "teraType": "Steel"},
        ]}},
    )
    out_default = aux_targets(b, opp, obs)
    out_off = aux_targets(b, opp, obs, dense_tera_targets=False)
    for k in out_default:
        assert np.array_equal(out_default[k], out_off[k])
    assert out_default["aux_tera"][0] == TYPE_ID["water"]
    assert out_default["aux_tera"][1] == -1


def test_dense_tera_hidden_and_preserve_public():
    obs = _obs(9)
    obs_before = {k: v.copy() for k, v in obs.items()}
    # Own battle has a conflicting last_request to verify no observer-request leakage.
    b = _battle(
        9,
        {"p2: Garchomp": _mon("garchomp", active=True), "p2: Rotom": _mon("rotomwash")},
        last_request={"side": {"pokemon": [
            {"ident": "p2: Garchomp", "teraType": "Bug"},
            {"ident": "p2: Rotom", "teraType": "Bug"},
        ]}},
    )
    opp = _opp_battle(
        9,
        {"p2: Garchomp": _mon("garchomp", tera_type="water"), "p2: Rotom": _mon("rotomwash", tera_type=None)},
        last_request={"side": {"pokemon": [
            {"ident": "p2: Garchomp", "teraType": "Water"},
            {"ident": "p2: Rotom", "teraType": "Steel"},
        ]}},
    )
    out = aux_targets(b, opp, obs, dense_tera_targets=True)
    # Matching public/post-Tera label is preserved; hidden label is filled from opp's private request.
    assert out["aux_tera"][0] == TYPE_ID["water"]
    assert out["aux_tera"][1] == TYPE_ID["steel"]
    # Policy-observation dict passed to aux_targets is invariant.
    for k in obs:
        assert np.array_equal(obs[k], obs_before[k])


def test_stale_tracker_poison_dark_regression():
    obs = _obs(9)
    obs_before = {k: v.copy() for k, v in obs.items()}
    b = _battle(9, {"p2: Zapdos": _mon("zapdosgalar", active=True)})
    opp = _opp_battle(
        9,
        {"p2: Zapdos": _mon("zapdosgalar", tera_type="poison", moves=("thunderouskick",))},
        last_request={"side": {"pokemon": [{"ident": "p2: Zapdos", "teraType": "Dark"}]}},
    )
    out_off = aux_targets(b, opp, obs, dense_tera_targets=False)
    out_on = aux_targets(b, opp, obs, dense_tera_targets=True)
    assert out_off["aux_tera"][0] == TYPE_ID["poison"]
    assert out_on["aux_tera"][0] == TYPE_ID["dark"]
    for k in out_off:
        if k != "aux_tera":
            assert np.array_equal(out_off[k], out_on[k])
    for k in obs:
        assert np.array_equal(obs[k], obs_before[k])


def test_missing_or_invalid_private_request_fallback():
    obs = _obs(9)
    b = _battle(9, {"p2: Rotom": _mon("rotomwash", active=True)})
    opp_none = _opp_battle(9, {"p2: Rotom": _mon("rotomwash")}, last_request=None)
    opp_empty = _opp_battle(9, {"p2: Rotom": _mon("rotomwash")}, last_request={"side": {"pokemon": [{"ident": "p2: Rotom"}]}})
    opp_invalid_fallback = _opp_battle(
        9,
        {"p2: Rotom": _mon("rotomwash", tera_type="water")},
        last_request={"side": {"pokemon": [{"ident": "p2: Rotom", "teraType": "NotAType"}]}},
    )
    opp_none_fallback = _opp_battle(9, {"p2: Rotom": _mon("rotomwash", tera_type="water")}, last_request=None)
    assert aux_targets(b, opp_none, obs, dense_tera_targets=True)["aux_tera"][0] == -1
    assert aux_targets(b, opp_empty, obs, dense_tera_targets=True)["aux_tera"][0] == -1
    assert aux_targets(b, opp_invalid_fallback, obs, dense_tera_targets=True)["aux_tera"][0] == TYPE_ID["water"]
    assert aux_targets(b, opp_none_fallback, obs, dense_tera_targets=True)["aux_tera"][0] == TYPE_ID["water"]


def test_reordered_request_and_team():
    obs = _obs(9)
    b = _battle(9, {
        "p2: Zapdos": _mon("zapdos", active=True),
        "p2: Garchomp": _mon("garchomp"),
        "p2: Heatran": _mon("heatran"),
    })
    # opp.team and opp.last_request.side.pokemon are both in different orders from b.opponent_team.
    opp = _opp_battle(
        9,
        {
            "p2: Heatran": _mon("heatran"),
            "p2: Zapdos": _mon("zapdos"),
            "p2: Garchomp": _mon("garchomp"),
        },
        last_request={"side": {"pokemon": [
            {"ident": "p2: Garchomp", "teraType": "Ground"},
            {"ident": "p2: Heatran", "teraType": "Grass"},
            {"ident": "p2: Zapdos", "teraType": "Electric"},
        ]}},
    )
    out = aux_targets(b, opp, obs, dense_tera_targets=True)
    assert out["aux_tera"][0] == TYPE_ID["electric"]
    assert out["aux_tera"][1] == TYPE_ID["ground"]
    assert out["aux_tera"][2] == TYPE_ID["grass"]


def test_species_fallback_unambiguous_and_ambiguous():
    obs = _obs(9)
    # Ident mismatch (e.g., illusion): seen key is "p2: IllusionA" / "p2: IllusionB"
    b = _battle(9, {
        "p2: FakeZoroark": _mon("zoroark", active=True),
        "p2: FakeRotom": _mon("rotomwash"),
    })
    opp = _opp_battle(
        9,
        {
            "p2: TrueZoroark": _mon("zoroark"),
            "p2: RotomOne": _mon("rotomwash"),
            "p2: RotomTwo": _mon("rotomwash"),
        },
        last_request={"side": {"pokemon": [
            {"ident": "p2: TrueZoroark", "teraType": "Dark"},
            {"ident": "p2: RotomOne", "teraType": "Steel"},
            {"ident": "p2: RotomTwo", "teraType": "Fairy"},
        ]}},
    )
    out = aux_targets(b, opp, obs, dense_tera_targets=True)
    # Unambiguous species fallback resolves "p2: TrueZoroark" -> Dark
    assert out["aux_tera"][0] == TYPE_ID["dark"]
    # Ambiguous species fallback (2x rotomwash) must NOT create a dense target
    assert out["aux_tera"][1] == -1


def test_gen4_unchanged():
    obs = _obs(4)
    b = _battle(4, {"p2: Tyranitar": _mon("tyranitar", active=True)})
    opp = _opp_battle(
        4,
        {"p2: Tyranitar": _mon("tyranitar")},
        last_request={"side": {"pokemon": [{"ident": "p2: Tyranitar", "teraType": "Rock"}]}},
    )
    out_off = aux_targets(b, opp, obs, dense_tera_targets=False)
    out_on = aux_targets(b, opp, obs, dense_tera_targets=True)
    for k in out_off:
        assert np.array_equal(out_off[k], out_on[k])
    assert out_on["aux_tera"][0] == -1


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_node_dense_tera_fixtures():
    js_test = Path(__file__).with_name("test_dense_tera.js")
    subprocess.run(["node", str(js_test)], check=True)
