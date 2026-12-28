"""The new cells of feats["tera_matchups"] against Pokémon Showdown's own simulator, before any training (docs/council/astra-20261227/TERA-MATCHUPS-SPEC.md, section 4).

    python -m scripts.netv2_teramatch.simcheck [--out FILE.json]

A posterior with one type and one possible opposing attack makes each column of the table one single cell, so the cells are read exactly as the network gets them, in both directions:
our move on them (ours plain / after Tera x theirs plain / after each Tera) and their move on us (theirs as it is, plain or Terastallized x ours plain / after Tera).
Accepted: |mean damage - simulator's mean| <= max(3 HP, 4%); P(KO) within 3/16 near the threshold, exact (1e-6) for immunities and for HP at least 8 below the lowest or above the highest roll."""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from porygon.v2 import encoder as E
from porygon.v2.damage import COL, FCOL, DamageFeatures
from porygon.v2.spec import INDEX, TYPE_ID

ALL = [t.capitalize() for t in TYPE_ID]  # 18 types and Stellar
HP_ROOM = 8


def mon(species, ability="Pressure", item="", level=80, move=None, status="", boosts=None):
    return dict(species=species, ability=ability, item=item, level=level, move=move, status=status, boosts=boosts or {})


def fixtures():
    """name -> (attacker, defender, weather, terrain, the attacker's Tera types, the defender's); "" = no Tera."""
    every, few = [""] + ALL, ["", "Water", "Ground", "Steel"]
    fx = {"terablast, all 400": (mon("Snorlax", move="Tera Blast"), mon("Dragonite"), "", "", every, every)}
    one = {"Normal": "Body Slam", "Fire": "Flamethrower", "Water": "Surf", "Electric": "Thunderbolt", "Grass": "Energy Ball", "Ice": "Ice Beam", "Fighting": "Close Combat", "Poison": "Sludge Bomb",
           "Ground": "Earthquake", "Flying": "Brave Bird", "Psychic": "Psychic", "Bug": "X-Scissor", "Rock": "Power Gem", "Ghost": "Shadow Ball", "Dragon": "Dragon Pulse", "Dark": "Dark Pulse",
           "Steel": "Flash Cannon", "Fairy": "Moonblast"}
    for t, m in one.items():  # immunities, weaknesses, ordinary STAB (Mew: only Psychic) and Tera STAB
        fx[f"chart {t}"] = (mon("Mew", move=m), mon("Blissey"), "", "", ["", t, "Water"], every)
    fx["retained STAB"] = (mon("Charizard", move="Flamethrower"), mon("Blissey"), "", "", every, few)
    fx["adaptability"] = (mon("Porygon-Z", "Adaptability", move="Tri Attack"), mon("Blissey"), "", "", ["", "Normal", "Ghost", "Stellar"], few)
    fx["weak move, 60 power"] = (mon("Scizor", move="Fury Cutter"), mon("Blissey"), "", "", ["", "Bug", "Steel", "Stellar"], few)
    fly = ["", "Flying", "Steel", "Water", "Stellar"]
    for name, d in (("lose", mon("Corviknight")), ("gain", mon("Heatran")), ("levitate", mon("Rotom-Heat", "Levitate")), ("balloon", mon("Heatran", item="Air Balloon"))):
        for an, a in (("", mon("Excadrill", "Sand Rush", move="Earthquake")), (", Mold Breaker", mon("Excadrill", "Mold Breaker", move="Earthquake"))):
            fx[f"Earthquake, {name}{an}"] = (a, d, "", "", ["", "Ground", "Stellar"], fly)
    for w in ("snowscape", "sandstorm"):
        kind = {"snowscape": "Ice", "sandstorm": "Rock"}[w]
        for dn, d in (("gain", mon("Blissey")), ("have", mon("Glaceon" if kind == "Ice" else "Lycanroc"))):
            for m in ("Body Slam", "Psychic"):
                fx[f"{w}, {dn}, {m}"] = (mon("Mew", move=m), d, w, "", ["", "Psychic"], ["", kind, "Water", "Stellar"])
        fx[f"{w}, Body Press"] = (mon("Avalugg" if kind == "Ice" else "Bastiodon", "Sturdy", move="Body Press"), mon("Snorlax"), w, "", ["", kind, "Fighting", "Water", "Stellar"], ["", kind])
    for t, m in (("electricterrain", "Thunderbolt"), ("mistyterrain", "Dragon Pulse"), ("psychicterrain", "Psychic"), ("grassyterrain", "Energy Ball")):
        for an, a in (("ground", "Mew"), ("air", "Dragonite")):
            for dn, d in (("ground", "Blissey"), ("air", "Corviknight")):
                fx[f"{t}, {an} on {dn}"] = (mon(a, "Inner Focus", move=m), mon(d), "", t, ["", "Flying", "Steel", "Stellar"], ["", "Flying", "Water", "Stellar"])
    for w in ("sunnyday", "raindance"):
        fx[f"{w}, Flamethrower"] = (mon("Charizard", move="Flamethrower"), mon("Blissey"), w, "", ["", "Fire", "Water"], ["", "Water"])
    fx["Freeze-Dry"] = (mon("Glaceon", move="Freeze-Dry"), mon("Swampert"), "", "", ["", "Ice", "Water", "Stellar"], every)
    fx["Freeze-Dry, plain"] = (mon("Glaceon", move="Freeze-Dry"), mon("Blissey"), "", "", ["", "Ice"], every)
    frail = dict(level=30)
    fx["Focus Sash"] = (mon("Mew", move="Close Combat"), mon("Pikachu", item="Focus Sash", **frail), "", "", ["", "Fighting"], ["", "Ghost", "Steel", "Water"])
    fx["Sturdy"] = (mon("Mew", move="Close Combat"), mon("Magnemite", "Sturdy", **frail), "", "", ["", "Fighting"], ["", "Ghost", "Water"])
    fx["Sturdy, Mold Breaker"] = (mon("Excadrill", "Mold Breaker", move="Earthquake"), mon("Magnemite", "Sturdy", **frail), "", "", ["", "Ground"], ["", "Flying", "Water"])
    fx["Seismic Toss"] = (mon("Blissey", move="Seismic Toss"), mon("Snorlax"), "", "", ["", "Fighting", "Stellar"], ["", "Ghost", "Water", "Stellar"])
    fx["Night Shade"] = (mon("Dusclops", move="Night Shade"), mon("Snorlax"), "", "", ["", "Ghost"], ["", "Normal", "Dark", "Water"])
    fx["Super Fang"] = (mon("Raticate", move="Super Fang"), mon("Snorlax"), "", "", ["", "Normal"], ["", "Ghost", "Water"])
    fx["status move"] = (mon("Mew", move="Toxic"), mon("Snorlax"), "", "", ["", "Poison"], ["", "Steel"])
    for ab, m, t in (("Volt Absorb", "Thunderbolt", "Ground"), ("Thick Fat", "Ice Beam", "Dragon"), ("Filter", "Surf", "Fire"), ("Solid Rock", "Energy Ball", "Water")):
        fx[f"{ab}, {m}"] = (mon("Mew", move=m), mon("Snorlax", ab), "", "", ["", "Water"], ["", t, "Steel", "Stellar"])
    for ab, m in (("Heatproof", "Flamethrower"), ("Dry Skin", "Flamethrower"), ("Fluffy", "Flamethrower"), ("Fluffy", "Body Slam"), ("Purifying Salt", "Shadow Ball"), ("Water Bubble", "Flamethrower"),
                  ("Ice Scales", "Ice Beam"), ("Fur Coat", "Body Slam"), ("Multiscale", "Ice Beam")):
        for an in ("Pressure", "Mold Breaker"):
            fx[f"{ab}, {m}, {an}"] = (mon("Mew", an, move=m), mon("Snorlax", ab), "", "", ["", "Water"], ["", "Grass", "Steel", "Stellar"])
    for a, item, m, ts in (("Technician", "", "Fury Cutter", ("Bug", "Stellar")), ("Technician", "", "Mud Shot", ("Ground", "Stellar")), ("Pressure", "Silver Powder", "Fury Cutter", ("Bug", "Stellar")),
                           ("Sheer Force", "", "Mud Shot", ("Ground", "Stellar")), ("Tough Claws", "Life Orb", "Fury Cutter", ("Bug", "Stellar")), ("Pixilate", "", "Rapid Spin", ("Fairy", "Normal", "Stellar"))):
        fx[f"power below 60, {a} {item} {m}"] = (mon("Scizor", a, item, move=m), mon("Blissey"), "", "", ["", *ts], few)
    for m, ts in (("Stored Power", ("Psychic", "Stellar")), ("Last Respects", ("Ghost", "Stellar")), ("Acrobatics", ("Flying", "Stellar")), ("Fake Out", ("Normal", "Stellar")), ("Grassy Glide", ("Grass", "Stellar"))):
        fx[f"power below 60, {m}"] = (mon("Scizor", item="Leftovers", move=m), mon("Blissey"), "", "", ["", *ts], few)
    fx["Dragon in Misty Terrain, Mold Breaker"] = (mon("Haxorus", "Mold Breaker", move="Dragon Claw"), mon("Blissey"), "", "mistyterrain", ["", "Dragon", "Stellar"], ["", "Flying", "Water"])
    for it_ in ("Life Orb", "Choice Band", "Choice Specs", "Assault Vest", "Eviolite", "Leftovers"):
        fx[f"items, {it_}"] = (mon("Mew", item=it_ if it_[:4] in ("Life", "Choi") else "", move="Body Slam" if it_ == "Choice Band" else "Ice Beam"), mon("Chansey", item=it_ if it_[:4] not in ("Life", "Choi") else ""), "", "",
                               ["", "Ice", "Normal"], few)
    fx["Body Press, Eviolite and Choice Band"] = (mon("Chansey", item="Eviolite", move="Body Press"), mon("Snorlax"), "", "", ["", "Fighting"], few)
    fx["Body Press, Choice Band"] = (mon("Bastiodon", item="Choice Band", move="Body Press"), mon("Snorlax"), "", "", ["", "Fighting"], few)
    fx["Foul Play"] = (mon("Mew", move="Foul Play"), mon("Snorlax"), "", "", ["", "Dark"], few)
    fx["Psyshock"] = (mon("Mew", move="Psyshock"), mon("Snorlax"), "", "", ["", "Fighting"], few)
    # what Codex's review found (docs/council/astra-20261227/TERA-MATCHUPS-REVIEW.md)
    blast = ["", "Flying", "Fire", "Stellar"]
    for nm, a in (("burned", dict(status="brn")), ("Choice Specs", dict(item="Choice Specs")), ("Choice Band", dict(item="Choice Band")), ("Special Attack up", dict(boosts={"spa": 2})), ("Attack down", dict(boosts={"atk": -1})),
                  ("Huge Power", dict(ability="Huge Power"))):
        fx[f"Tera Blast, {nm}"] = (mon("Dragonite", move="Tera Blast", **a), mon("Blissey"), "", "", blast, few)
        fx[f"Tera Blast, {nm}, Mew"] = (mon("Mew", move="Tera Blast", **a), mon("Snorlax"), "", "", blast, few)
    fx["Photon Geyser, Choice Band"] = (mon("Mew", item="Choice Band", move="Photon Geyser", boosts={"spa": 1}), mon("Snorlax"), "", "", ["", "Psychic"], few)
    for m in ("Earthquake", "Bulldoze"):
        for an in ("Sand Rush", "Mold Breaker"):
            for d, dab in (("Heatran", "Flash Fire"), ("Corviknight", "Pressure"), ("Rotom-Heat", "Levitate")):
                fx[f"grassyterrain, {m}, {an}, {d}"] = (mon("Excadrill", an, move=m), mon(d, dab), "", "grassyterrain", ["", "Ground", "Stellar"], fly)
    fx["mistyterrain, Mold Breaker on Levitate"] = (mon("Haxorus", "Mold Breaker", move="Dragon Claw"), mon("Rotom-Heat", "Levitate"), "", "mistyterrain", ["", "Dragon", "Stellar"], fly)
    for an in ("Sand Rush", "Mold Breaker"):
        fx[f"Fur Coat, Persian, {an}"] = (mon("Excadrill", an, move="Earthquake"), mon("Persian-Alola", "Fur Coat"), "", "", ["", "Ground"], ["", "Poison", "Flying", "Steel"])
        fx[f"Fur Coat, Persian, special, {an}"] = (mon("Excadrill", an, move="Flash Cannon"), mon("Persian-Alola", "Fur Coat"), "", "", ["", "Steel"], ["", "Poison", "Fairy"])
        fx[f"Marvel Scale, {an}"] = (mon("Excadrill", an, move="Earthquake"), mon("Milotic", "Marvel Scale", status="brn"), "", "", ["", "Ground"], ["", "Poison", "Flying", "Steel"])
        fx[f"Tablets of Ruin, {an}"] = (mon("Excadrill", an, move="Iron Head"), mon("Wo-Chien", "Tablets of Ruin"), "", "", ["", "Steel"], ["", "Fairy", "Water"])
        fx[f"Vessel of Ruin, {an}"] = (mon("Excadrill", an, move="Flash Cannon"), mon("Ting-Lu", "Vessel of Ruin"), "", "", ["", "Steel"], ["", "Fairy", "Water"])
    fx["Expert Belt"] = (mon("Mew", item="Expert Belt", move="Ice Beam"), mon("Snorlax"), "", "", ["", "Ice"], ["", "Dragon", "Steel", "Flying"])
    fx["Tinted Lens"] = (mon("Mew", "Tinted Lens", move="Ice Beam"), mon("Snorlax"), "", "", ["", "Ice"], ["", "Dragon", "Steel", "Fire"])
    fx["Wonder Guard"] = (mon("Mew", move="Ice Beam"), mon("Shedinja", "Wonder Guard"), "", "", ["", "Ice"], ["", "Dragon", "Steel"])
    return fx


def simulate(cases, workers):
    js = os.path.join(os.path.dirname(__file__), "sim.js")
    run = lambda part: subprocess.run(["node", js], input=json.dumps(part), capture_output=True, text=True, check=True).stdout.splitlines()  # noqa: E731
    with ThreadPoolExecutor(workers) as pool:
        parts = list(pool.map(run, [cases[k::workers] for k in range(workers)]))
    out = [None] * len(cases)
    for k, lines in enumerate(parts):
        for i, line in enumerate(lines):
            out[k + i * workers] = json.loads(line)
    assert all(out)
    return out


tid = lambda t: TYPE_ID[t.lower()] if t else 0  # noqa: E731
key = lambda s: "".join(ch for ch in s.lower() if ch.isalnum())  # noqa: E731


def observation(atk, dfn, ia, id_, weather, terrain, a_now, a_tera, d_tera, hp, ours_moves):
    """`atk` (mon index `ia`, with its move) against `dfn` (`id_`); a_now: the attacker is Terastallized already (only for theirs); d_tera / a_tera: the Tera type each side could still use."""
    o = E.empty(9)
    for i, (m, inf), tera, now in ((ia, atk, a_tera, a_now), (id_, dfn, d_tera, False)):
        o["species"][i] = INDEX["species"].get(key(m["species"]), 1)
        o["types"][i] = ([tid(t) for t in inf["types"]] + [0, 0])[:2]
        n = o["mon_num"][i]
        n[COL["present"]] = n[COL["active"]] = n[COL["revealed"]] = 1
        n[COL["mine"]], n[COL["level"]], n[COL["log_weight"]] = float(i == 0), m["level"] / 100, np.log10(inf["weight"]) / 3
        o["stats"][i] = inf["stats"]
        if m["status"]:
            n[COL["status_" + m["status"]]] = 1
        for k, st in enumerate(("atk", "def", "spa", "spd", "spe")):
            o["boosts"][i, k] = m["boosts"].get(st, 0)
        o["hp"][i] = [inf["stats"][0] if i == ia or hp is None else hp, inf["stats"][0]]
        n[COL["hp_frac"]] = o["hp"][i][0] / o["hp"][i][1]
        o["ability"][i, 0], o["ability_p"][i, 0] = INDEX["abilities"][key(m["ability"])], 1
        o["item"][i, 0], o["item_p"][i, 0] = INDEX["items"][key(m["item"])] if m["item"] else 0, 1
        if tera:
            o["tera_p"][i, tid(tera)] = 1
            if i == 0 or now:
                o["tera"][i] = tid(tera)
        n[COL["terastallized"]] = float(now)
    mv = key(atk[0]["move"])
    o["moves"][ia, 0], o["move_p"][ia, 0], o["move_type"][ia, 0], o["move_num"][ia, 0] = INDEX["moves"][mv], 0.37 if ia else 1, E.move_type_of(9, mv), [0 if ia else 1, 1, 1]
    if ia:
        o["moves"][0, 0], o["move_p"][0, 0], o["move_num"][0, 0] = INDEX["moves"][ours_moves], 1, [1, 1, 1]
        o["field_num"][FCOL["opp_used_tera"]] = float(a_now)
    names = {"snowscape": "weather_snow", "sandstorm": "weather_sandstorm", "sunnyday": "weather_sunnyday", "raindance": "weather_raindance"}
    if weather:
        o["field_num"][FCOL[names[weather]]] = 1
    if terrain:
        o["field_num"][FCOL["terrain_" + terrain]] = 1
    o["field_num"][FCOL["can_tera"]] = float(bool(o["tera"][0]))
    o["action_mask"][6], o["action_mask"][22] = 1, float(bool(o["tera"][0]))
    return o


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    torch.set_num_threads(1)
    cells = []  # (fixture, attacker, defender, weather, terrain, attacker's Tera, defender's Tera)
    for name, (atk, dfn, w, t, at, dt) in fixtures().items():
        cells += [(name, atk, dfn, w, t, x, y) for x in at for y in dt]
    sims = simulate([{"a": {**atk, "tera": x}, "d": {**dfn, "tera": y}, "weather": w, "terrain": t, "aTera": bool(x), "dTera": bool(y)} for _, atk, dfn, w, t, x, y in cells], a.workers)
    obs, where = [], []
    for c, ((name, atk, dfn, w, t, x, y), s) in enumerate(zip(cells, sims)):
        full, lo, hi, left = s["d"]["stats"][0], min(s["rolls"]), max(s["rolls"]), np.array(s["left"])
        hps = {"full": None}
        if hi > 0 and left.max() == hi and name != "Super Fang" and "Multiscale" not in name:  # not for Focus Sash / Sturdy and damage that depends on HP
            hps |= {k: v for k, v in (("near", sorted(s["rolls"])[7]), ("sure", lo - HP_ROOM), ("never", hi + HP_ROOM)) if 0 < v < full}
        for mode, hp in hps.items():
            for ours in (True, False):
                if not ours and x == "Stellar":
                    continue  # no features against an active that is Stellar already
                # for a cell without Tera the other half of the table still needs a type: any
                o = observation((atk, s["a"]), (dfn, s["d"]), 0 if ours else 6, 6 if ours else 0, w, t, bool(x) and not ours, x or ("Water" if ours else ""), y or "Water", hp, "swordsdance")
                obs.append(o)
                where.append((c, mode, ours, hp or full))
    keys = obs[0].keys()
    out = []
    with torch.no_grad():
        for b in range(0, len(obs), 512):
            out.append(DamageFeatures(9, tera_matchups=True)({k: torch.as_tensor(np.stack([o[k] for o in obs[b:b + 512]])) for k in keys})["tera_matchups"].double())
    f = torch.cat(out).numpy()
    rows, bad = {}, []
    for (c, mode, ours, hp), g in zip(where, f):
        name, atk, dfn, w, t, x, y = cells[c]
        s = sims[c]
        rolls, left = np.array(s["rolls"], float), np.array(s["left"], float)
        if ours:
            r = 4 if x else 0
            valid, z = g[r, 15], g[r, 10:12] if y else g[r, 8:10]
        else:
            valid, z = g[4, 14], g[4, 4:6] if y else g[4, 0:2]
            best, mean = z, g[4, 6:8] if y else g[4, 2:4]
            assert np.allclose(best, 0.37 * mean, atol=1e-6), (name, best, mean)  # one attack: maximum = p x its cell, mean = its cell
            z = mean
        if name == "status move":
            assert valid == 0 and (z == 0).all() and rolls.max() == 0
            continue
        assert valid == 1, (name, x, y, ours)
        dmg, sim = z[0] * 2 * hp, min(rolls.mean(), 2 * hp)
        ko = (left >= hp).mean()
        err, kerr = abs(dmg - sim), abs(z[1] - ko)
        exact = rolls.max() == 0 or hp <= rolls.min() - HP_ROOM or hp >= rolls.max() + HP_ROOM
        ok = err <= max(3, 0.04 * sim) + 1e-6 and kerr <= (1e-6 if exact else 3 / 16 + 1e-6)
        rows.setdefault((name, "ours" if ours else "theirs"), []).append((err, err / max(sim, 1e-9) if sim else 0.0, kerr, exact, rolls.max() == 0))
        if not ok:
            bad.append(dict(fixture=name, ours=ours, attacker_tera=x, defender_tera=y, hp=hp, mode=mode, damage=round(float(dmg), 2), simulator=round(float(sim), 2), ko=round(float(z[1]), 4), simulator_ko=round(float(ko), 4)))
    n = sum(len(v) for v in rows.values())
    every = np.array([(e, r, k, x, i) for v in rows.values() for e, r, k, x, i in v], float)
    print(f"{len(cells)} simulated cells ({16 * len(cells)} battles), {n} comparisons; {int(every[:, 4].sum())} of them immune; mean damage error {every[:, 0].mean():.2f} HP, largest {every[:, 0].max():.2f} HP; "
          f"largest P(KO) error near the threshold {16 * every[every[:, 3] == 0, 2].max():.2f}/16, elsewhere {every[every[:, 3] == 1, 2].max():.1e}")
    for (name, side), v in rows.items():
        v = np.array(v, float)
        if any(b["fixture"] == name for b in bad):
            print(f"  {name} ({side}): {len(v)} comparisons, largest error {v[:, 0].max():.2f} HP ({100 * v[:, 1].max():.1f}%), P(KO) {16 * v[:, 2].max():.2f}/16")
    print(f"NOT ACCEPTED: {len(bad)}" if bad else "ACCEPTED: every comparison within its tolerance")
    for b in bad[:40]:
        print("  ", b)
    if a.out:
        json.dump({"cells": len(cells), "comparisons": n, "bad": bad, "fixtures": {f"{k[0]} ({k[1]})": [len(v), max(x[0] for x in v), max(x[2] for x in v)] for k, v in rows.items()}}, open(a.out, "w"), indent=1)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
