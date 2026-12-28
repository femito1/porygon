"""feats["tera_matchups"] (porygon.v2.damage) and the networks that read it: every column against the single cells it is made of, the cells against Showdown's own simulator, the masks, and that nothing changes for a
network without it or right after it is added."""
import copy
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from porygon.v2 import encoder as E
from porygon.v2.damage import COL, FCOL, DamageFeatures
from porygon.v2.model import Net, batch_to_tensors, load, model_keys, save
from porygon.v2.spec import INDEX, TYPE_ID
from porygon.v2.stacked import OppStack, signature
from porygon.v2.synthetic import synthetic_obs
from tests.test_v2_damage import batch_of, position

torch.set_num_threads(1)
REPO = Path(__file__).resolve().parent.parent
SMALL = dict(d_model=32, n_layers=2, n_heads=4, ffn_mult=1, d_move=16, d_species=16, d_move_emb=16, d_item=8, d_ability=8, d_type=8, pair_hidden=8, value_hidden=32)
T = TYPE_ID
FIRE, STELLAR = T["fire"], T["stellar"]


def scene(own=("normal",), opp=("steel",), moves=("earthquake", "flamethrower", "swordsdance"), theirs=(("earthquake", 1.0), ("surf", 0.5), ("toxic", 1.0)), own_tera="flying", post=(("flying", 0.25), ("water", 0.75)), hp=300.0):
    """Our mon 0 against their mon 6, both sides able to Terastallize; every move legal in both versions."""
    o = position(9, atk_types=own, def_types=opp, def_hp=(hp, 300.0))
    for i, ms in ((0, [(m, 1.0) for m in moves]), (6, theirs)):
        for j, (m, p) in enumerate(ms):
            o["moves"][i, j], o["move_p"][i, j], o["move_type"][i, j] = INDEX["moves"][m], p, E.move_type_of(9, m)
            o["move_num"][i, j] = [float(p == 1), 1, 1]
    o["tera"][0] = T[own_tera] if own_tera else 0
    if own_tera:
        o["tera_p"][0, T[own_tera]] = 1
    for t, p in post:
        o["tera_p"][6, T[t]] = p
    o["field_num"][FCOL["can_tera"]] = 1
    o["action_mask"][[6 + j for j in range(len(moves))] + [22 + j for j in range(len(moves))]] = 1
    return o


def feats(o):
    out = DamageFeatures(9, tera_matchups=True)(batch_of([o]))
    old = DamageFeatures(9)(batch_of([o]))
    assert set(out) == set(old) | {"tera_matchups"} and all(torch.equal(out[k], old[k]) for k in old)  # the old features stay the same to the last bit
    return out["tera_matchups"][0].double()


def cell(o, i, j, tera):
    """(min(damage / HP, 2) / 2, P(KO)) of mon i's move j against the other active, with {mon: Tera type}: one single cell, from the same position with one possible attack and one possible Tera type.
    scripts/netv2_teramatch/simcheck.py holds these cells against Showdown's simulator."""
    o, row, c = alone(o, i, j, tera)
    return feats(o)[row, c:c + 2]


def alone(o, i, j, tera):
    o = copy.deepcopy(o)
    if i == 0:
        o["tera_p"][6] = 0
        o["tera_p"][6, tera.get(6, FIRE)] = 1
        return o, j + 4 * (0 in tera), 10 if 6 in tera else 8
    o["move_p"][6, [k for k in range(24) if k != j]] = 0
    o["move_p"][6, j] = 1
    return o, int(np.flatnonzero(o["action_mask"][22:26])[0]) + 4, 6 if 0 in tera else 2


def by_hand(o, theirs):
    """The 8 x 16 table, cell by cell: the first pass collects the positions, one call computes them, the second pass fills the table."""
    asked = []
    table(o, theirs, lambda *a: asked.append(alone(*a)) or torch.zeros(2, dtype=torch.double))
    x = DamageFeatures(9, tera_matchups=True)(batch_of([a[0] for a in asked]))["tera_matchups"].double()
    got = iter([x[n, row, c:c + 2] for n, (_, row, c) in enumerate(asked)])
    return table(o, theirs, lambda *_: next(got))


def table(o, theirs, cell):
    want = torch.zeros(8, 16, dtype=torch.double)
    own_t = int(o["tera"][0])
    q = {t: float(p) for t, p in enumerate(o["tera_p"][6]) if p > 0}
    total = sum(q.values())
    ok = [(j, p) for j, (m, p) in enumerate(theirs) if m not in ("toxic", "swordsdance")]
    for j in range(4):
        for r, tera in ((j, {}), (4 + j, {0: own_t})):
            if not o["action_mask"][(6 if r < 4 else 18) + r]:
                continue
            if r >= 4:
                for y, state in enumerate(({}, tera)):
                    z = torch.stack([p * cell(o, 6, k, state) for k, p in ok])
                    want[r, 4 * y:4 * y + 2], want[r, 4 * y + 2:4 * y + 4] = z.amax(0), z.sum(0) / sum(p for _, p in ok)
                want[r, 14] = 1
            if INDEX["moves"]["swordsdance"] == int(o["moves"][0, j]):
                continue
            z0 = cell(o, 0, j, tera)
            zt = {t: cell(o, 0, j, tera | {6: t}) for t in q}
            want[r, 8:10] = z0
            want[r, 10:12] = sum(p / total * zt[t] for t, p in q.items())
            want[r, 12:14] = sum(p / total * (z0 - zt[t]).clamp(min=0) for t, p in q.items())
            want[r, 15] = 1
    return want


NINE = ("bug", "dark", "dragon", "electric", "fairy", "fighting", "fire", "flying", "stellar")
CASES = {
    "plain": {}, "one type": dict(post=(("ghost", 1.0),)), "nine types": dict(post=tuple((t, 0.02 * (k + 1)) for k, t in enumerate(NINE))),
    "own stellar": dict(own_tera="stellar", own=("flying", "normal")), "their stellar": dict(post=(("stellar", 1.0),), opp=("flying",)),
    "lose flying": dict(own=("flying",), own_tera="steel", opp=("flying", "dragon"), post=(("ground", 0.6), ("fire", 0.4))),
    "stab": dict(own=("ground", "fire"), own_tera="fire", hp=120.0), "tera blast": dict(moves=("terablast", "flamethrower"), own_tera="ice", opp=("dragon", "flying")),
    "stellar blast": dict(moves=("terablast", "earthquake"), own_tera="stellar"),
}
FIELDS = ({}, {"weather_snow": 1}, {"weather_sandstorm": 1}, {"terrain_electricterrain": 1}, {"terrain_mistyterrain": 1}, {"terrain_psychicterrain": 1}, {"weather_sunnyday": 1})


@pytest.mark.parametrize("name", CASES)
def test_every_column_against_its_cells(name):
    kw = CASES[name]
    theirs = (("earthquake", 1.0), ("surf", 0.5), ("toxic", 1.0), ("dragonpulse", 0.3), ("thunderbolt", 0.2), ("psychic", 0.4), ("bodypress", 0.1), ("terablast", 0.6))
    for field in FIELDS:
        for extra in ({}, {"own": "ice", "opp": "rock"}, {"own": "rock", "opp": "ice"}):
            k = {**kw, "theirs": theirs}
            if extra:
                k |= {"own": (extra["own"],), "opp": (extra["opp"],)}
            o = scene(**k)
            for f, v in field.items():
                o["field_num"][FCOL[f]] = v
            got, want = feats(o), by_hand(o, theirs)
            assert (got - want).abs().max() < 1e-5, (field, extra, (got - want).abs().max(), (got - want).abs().argmax())
    assert want[4:, :14].abs().sum() > 0


@pytest.mark.skipif(shutil.which("node") is None or not (REPO / "pokemon-showdown/dist/sim/index.js").exists(), reason="no simulator")
def test_cells_against_the_simulator():
    r = subprocess.run([sys.executable, "-m", "scripts.netv2_teramatch.simcheck"], cwd=REPO, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": "src:."})
    assert r.returncode == 0 and "ACCEPTED: every comparison within its tolerance" in r.stdout, r.stdout[-3000:] + r.stderr[-2000:]


def test_ground_contact_items_and_abilities():
    theirs = (("earthquake", 1.0), ("thunderbolt", 0.5))
    for ability in ("levitate", "moldbreaker", "sturdy", "thickfat", "filter", "pressure"):
        for item in ("airballoon", "focussash", "leftovers", "choiceband"):
            for hp in (300.0, 90.0):
                o = scene(own=("steel",), own_tera="electric", theirs=theirs, hp=hp)
                for i in (0, 6):
                    o["ability"][i, 0], o["item"][i, 0], o["item_p"][i, 0] = INDEX["abilities"][ability], INDEX["items"][item], 1
                o["field_num"][FCOL["terrain_electricterrain"]] = 1
                assert (feats(o) - by_hand(o, theirs)).abs().max() < 1e-5, (ability, item, hp)
    f = feats(scene(own=("flying",), own_tera="steel", theirs=theirs[:1]))
    assert f[4, 0] < 1e-6 and f[4, 4] > 0.1  # Earthquake: nothing now, hits after Flying is gone
    o = scene(own=("steel",), own_tera="flying", theirs=theirs)
    f = feats(o)
    assert f[4, 0] > 0.1 and f[4, 6] < f[4, 2]  # and the other way round (Thunderbolt stays)


def test_already_terastallized():
    theirs = (("earthquake", 1.0), ("surf", 0.5))
    o = scene(own=("steel",), own_tera="flying", theirs=theirs)
    o["mon_num"][0, COL["terastallized"]], o["field_num"][FCOL["can_tera"]], o["field_num"][FCOL["used_tera"]], o["action_mask"][22:26] = 1, 0, 1, 0
    f = feats(o)
    assert (f[4:] == 0).all() and (f[:2, 15] == 1).all() and (f[:, 14] == 0).all()
    assert torch.allclose(f[0, 8:10], cell(o, 0, 0, {}), atol=1e-6)
    o = scene(theirs=theirs, opp=("rock",))  # theirs is: their real defence and attack count, their choice of Tera is over
    o["mon_num"][6, COL["terastallized"]], o["field_num"][FCOL["opp_used_tera"]], o["tera"][6], o["tera_p"][6] = 1, 1, T["ice"], 0
    o["tera_p"][6, T["ice"]] = 1
    f = feats(o)
    assert (f[:, 8:14] == 0).all() and (f[:, 15] == 0).all() and (f[4:7, 14] == 1).all()
    assert torch.allclose(f[4, 0:2], torch.stack([p * cell(o, 6, j, {}) for j, (_, p) in enumerate(theirs)]).amax(0), atol=1e-6)


def test_masks():
    rows = lambda f: (f[:, 14].tolist(), f[:, 15].tolist())  # noqa: E731
    i_ok, o_ok = [0] * 4 + [1, 1, 1, 0], [1, 1, 0, 0] * 2  # three moves, the third a status move, the fourth slot empty
    assert rows(feats(scene())) == (i_ok, o_ok)

    def changed(fn, **kw):
        o = scene(**kw)
        fn(o)
        f = feats(o)
        assert (f[f[:, 14] == 0][:, :8] == 0).all() and (f[f[:, 15] == 0][:, 8:14] == 0).all()
        return rows(f)
    none = [0] * 8

    def put(key, ix, v):
        return lambda o: o[key].__setitem__(ix, v)
    F, M = (lambda n, v=1: put("field_num", FCOL[n], v)), (lambda i, n, v=1: put("mon_num", (i, COL[n]), v))
    for fn in (F("force_switch"), F("wait"), F("no_active"), F("gravity"), M(0, "active", 0), M(6, "active", 0), M(0, "fainted"), M(6, "fainted")):
        assert changed(fn) == (none, none)
    assert changed(lambda o: [M(1, "present")(o), M(1, "active")(o)]) == (none, none)  # two actives
    no_tera = ([0] * 8, [1, 1, 0, 0, 0, 0, 0, 0])
    assert changed(F("can_tera", 0)) == no_tera and changed(F("used_tera")) == no_tera and changed(lambda o: None, own_tera=None) == no_tera
    assert changed(put("action_mask", slice(22, 26), 0)) == no_tera
    assert changed(put("action_mask", 6, 0)) == (i_ok, [0, 1, 0, 0, 1, 1, 0, 0])
    assert changed(F("opp_used_tera")) == (i_ok, none)
    assert changed(put("tera_p", 6, 0)) == (i_ok, none) and changed(put("tera_p", (6, slice(1, 11)), 0.1)) == (i_ok, none)  # none, and more than nine
    assert changed(put("move_p", 6, 0)) == (none, o_ok)
    assert changed(lambda o: None, theirs=(("toxic", 1.0),)) == (none, o_ok)
    assert changed(put("move_num", (6, 0, 1), 0), theirs=(("earthquake", 1.0),)) == (none, o_ok)  # known and out of PP
    ball = lambda i: lambda o: [put("item", (i, 1), INDEX["items"]["ironball"])(o), put("item_p", (i, 1), 0.01)(o)]  # noqa: E731
    assert changed(ball(0)) == (none, o_ok) and changed(ball(6)) == (i_ok, none)

    for kind in ("ogerponhearthflame", "terapagosterastal"):  # their Tera changes more than the types: no hypothetical, the rest stays
        who = lambda i: put("species", i, INDEX["species"][kind])  # noqa: B023, E731
        assert changed(who(0)) == no_tera and changed(who(6)) == (i_ok, none)

    def stellar(i):
        def fn(o):
            o["tera"][i], o["mon_num"][i, COL["terastallized"]] = STELLAR, 1
        return fn
    assert changed(stellar(0)) == (none, none) and changed(stellar(6)) == (none, none)


def test_order_mixture_and_batch():
    a = scene(theirs=(("earthquake", 1.0), ("surf", 0.5)))
    b = scene(theirs=(("surf", 0.5), ("earthquake", 1.0)))
    assert torch.allclose(feats(a), feats(b), atol=1e-6)
    swapped = scene(moves=("flamethrower", "earthquake", "swordsdance"), theirs=(("earthquake", 1.0), ("surf", 0.5)))
    assert torch.allclose(feats(a)[[1, 0, 2, 3, 5, 4, 6, 7]], feats(swapped), atol=1e-6)
    one = {t: feats(scene(post=((t, 1.0),))) for t in ("flying", "water")}
    mix = feats(scene(post=(("flying", 0.25), ("water", 0.75))))
    assert torch.allclose(mix[:, 8:14], 0.25 * one["flying"][:, 8:14] + 0.75 * one["water"][:, 8:14], atol=1e-6)
    assert torch.allclose(feats(scene(post=(("flying", 0.1), ("water", 0.3)))), mix, atol=1e-6)  # only the shares count
    ob = {k: torch.as_tensor(v) for k, v in synthetic_obs(9, 24, 10, np.random.default_rng(3)).items()}
    ob["field_num"][:, [FCOL[n] for n in ("force_switch", "wait", "no_active", "gravity", "used_tera", "opp_used_tera")]] = 0
    ob["field_num"][:, FCOL["can_tera"]] = 1
    ob["tera_p"][:, 6:] = 0
    ob["tera_p"][:, 6:, 3:7] = 0.25
    trim, full = DamageFeatures(9, tera_matchups=True)(ob), DamageFeatures(9, trim=False, tera_matchups=True)(ob)
    assert trim["tera_matchups"][..., 14:].sum() > 20
    for k in trim:
        assert torch.allclose(trim[k], full[k], atol=1e-5), k
    single = torch.cat([DamageFeatures(9, tera_matchups=True)({k: v[i:i + 1] for k, v in ob.items()})["tera_matchups"] for i in range(24)])
    assert torch.allclose(single, trim["tera_matchups"], atol=1e-5) and torch.isfinite(single).all() and single.min() >= 0 and single.max() <= 1


def net_with(seed=0, loud=True, **cfg):
    torch.manual_seed(seed)
    net = Net(9, **SMALL, tera_matchups=True, **cfg).eval()
    net.own_tera_visible = True
    with torch.no_grad():
        for m in [net.policy_head, net.pair_mlp] + ([net.matchup_mlp] if loud else []):
            m[-1].weight.normal_(std=0.5)
    return net


def test_network(tmp_path):
    obs = [scene(), scene(own=("flying",), own_tera="steel"), scene(own_tera=None, post=())]
    t = {k: torch.as_tensor(np.stack([o[k] for o in obs])) for k in model_keys(9)}
    quiet = net_with(loud=False)
    torch.manual_seed(0)
    old = Net(9, **SMALL).eval()
    old.load_state_dict({k: v for k, v in quiet.state_dict().items() if not k.startswith(("matchup_mlp", "damage."))}, strict=False)
    a, b = quiet(t), old(t)
    assert torch.equal(a["logits"], b["logits"]) and torch.equal(a["value"], b["value"])  # just added: exactly the old network
    assert sum(p.numel() for p in Net(9, tera_matchups=True).matchup_mlp.parameters()) == 8992
    loud = net_with()
    c = loud(t)
    assert (c["logits"][:2] - b["logits"][:2]).abs().max() > 1e-3 and torch.equal(c["logits"][2], b["logits"][2])
    assert torch.allclose(c["logits"], loud(t, dmg=loud.damage_features(t))["logits"], atol=1e-6)
    lame = {**t, "action_mask": t["action_mask"].clone()}
    lame["field_num"] = t["field_num"].clone()
    lame["field_num"][:, FCOL["gravity"]] = 1
    base = {k: v for k, v in loud.damage_features(lame).items()}
    assert (base["tera_matchups"] == 0).all()
    base2 = dict(base)
    with torch.no_grad():
        x = loud(lame, dmg=base2)["logits"]
        loud.matchup_mlp[-1].bias.add_(100.0)
        assert torch.equal(x, loud(lame, dmg=base2)["logits"])  # learned biases do not leak into masked rows
        loud.matchup_mlp[-1].bias.sub_(100.0)
    save(loud, tmp_path / "n.pt")
    again = load(tmp_path / "n.pt")
    assert again.cfg["tera_matchups"] and torch.equal(again(t)["logits"], c["logits"])
    del loud.own_tera_visible
    with pytest.raises(AssertionError):
        save(loud, tmp_path / "m.pt")
    with pytest.raises(AssertionError):
        Net(4, **SMALL, tera_matchups=True)


def test_the_random_stream_stays_the_same():
    drawn = []
    for on in (False, True):
        torch.manual_seed(7)
        net = Net(9, **SMALL, tera_matchups=on)
        drawn.append((torch.rand(3), net.aux_opp_tera.detach().clone()))
    assert all(torch.equal(a, b) for a, b in zip(*drawn))


def test_stacked_equals_single():
    nets = [net_with(s) for s in range(3)]
    old = net_with(9)
    plain = Net(9, **SMALL).eval()
    assert signature(plain) != signature(old)
    rng = np.random.default_rng(5)
    obs = []
    for n in (3, 5, 2):
        ob = synthetic_obs(9, n, 9, rng)
        ob["field_num"][:, [FCOL[k] for k in ("force_switch", "wait", "no_active", "gravity", "used_tera", "opp_used_tera")]] = 0
        ob["field_num"][:, FCOL["can_tera"]] = 1
        ob["tera_p"][:, 6:] = 0
        ob["tera_p"][:, 6:, 3:7] = 0.25
        obs.append(ob)
    got, _ = OppStack(nets[0]).logits(nets, obs)
    seen = 0
    for net, ob, g in zip(nets, obs, got):
        t = batch_to_tensors(ob, "cpu", keys=model_keys(9))
        with torch.no_grad():
            want = net(t, aux=False)["logits"]
        seen += float(net.damage_features(t)["tera_matchups"][..., 14:].sum())
        legal = torch.from_numpy(ob["action_mask"]) > 0
        assert (want - g)[legal].abs().max() < 1e-4
    assert seen > 10
