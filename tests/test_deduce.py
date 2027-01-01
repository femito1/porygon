"""DEDUCE: what a battle shows about the opponent's sets (scripts/netv2_deduce)."""
import json
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "scripts/netv2_deduce"
NODE = os.environ.get("PORYGON_NODE") or shutil.which("node")
pytestmark = pytest.mark.skipif(not NODE or not (ROOT / "pokemon-showdown/dist/sim/index.js").exists(), reason="needs node and a built pokemon-showdown")


def node(*args, **env):
    return subprocess.run([NODE, *map(str, args)], capture_output=True, text=True, timeout=110, env={**os.environ, **env})


def test_each_rule_fires_where_it_should_and_keeps_quiet_where_it_may_not_speak():
    r = node(HERE / "fixtures.js")
    assert r.returncode == 0 and "WRONG" not in r.stdout and r.stdout.count("ok ") == 14, r.stdout + r.stderr


def test_random_play_never_throws_the_real_set_out():
    r = node(HERE / "random.js", 40, 77)
    assert r.returncode == 0, r.stderr
    tally = json.loads(r.stdout.split("thrown out ")[1].split("\n")[0])
    assert set(tally) == {"item", "hazard", "heal", "orb", "choice", "order", "damage"} and all(bad == 0 < n for n, bad in tally.values()), r.stdout
    assert "MISSED item" not in r.stdout


LEAK = """
const {TrackedBattle} = require('%(root)s/scripts/netv2_early_turn/clone'), {Teams, PRNG} = require('%(root)s/fastenv/js/ps'), host = require('%(root)s/scripts/netv2_ledger/host'), {Evidence} = require('%(root)s/scripts/netv2_deduce/evidence');
const F = 'gen9randombattle', rng = new PRNG([9, 9, 9, 9]), out = [];
for (let g = 0; g < 6; g++) {
  const run = new TrackedBattle(F, [5, g, 1, 1], [1, 2].map(k => Teams.generate(F, {seed: [5, g, 2, k]})));
  for (let n = 0; n < 24 && !run.sim.ended; n++) for (const s of run.sim.pendingSides()) { const r = run.sim.request(s), c = r.active && !r.forceSwitch ? r.active[0].moves.flatMap((m, i) => m.disabled ? [] : [`move ${i + 1}`]) : []; if (!c.length || !run.sim.choose(s, c[Math.floor(rng.random() * c.length)])) run.sim.choose(s, 'default'); }
  if (run.sim.ended || run.sim.pendingSides().length < 2) continue;
  const draw = (root, name, deduce) => [...Array(12)].map((_, k) => { const w = host.handle('world', {id: `w${k}`, root, seed: [1, 1, 1, k], worldSeed: [2, 2, 2, k], ...(deduce ? {deduce: true} : {})}); return w.sampled ? JSON.stringify(TrackedBattle.restore(host.roots.get(`w${k}`)).sim.battle.sides[1].pokemon.map(p => [p.set, p.item, p.ability])) : w.reason; });
  host.games.set('g', {run}); host.handle('isave', {id: 'g', root: 'sim', focal: 0});
  // a client's own stream alone, in which nothing of the simulator exists
  host.handle('ext', {id: 'client', stream: JSON.parse(JSON.stringify(run.streams[0])), focal: 0, username: 'p1'});
  const a = draw('sim', 's', true), b = draw('client', 'c', true), plain = draw('sim', 's', false), again = draw('sim', 's', false);
  const whole = new Evidence(0).feed(run.streams[0]), steps = new Evidence(0); for (let i = 1; i <= run.streams[0].length; i++) steps.feed(run.streams[0].slice(0, i));
  const said = e => JSON.stringify([...e.mons.values()].map(m => [m.key, m.item, m.known, e.left(m).length, m.seen.map(x => [x.source, x.turn])]));
  out.push({same: JSON.stringify(a) === JSON.stringify(b), other: JSON.stringify(a) !== JSON.stringify(plain), again: JSON.stringify(plain) === JSON.stringify(again), steps: said(whole) === said(steps), drawn: a.filter(x => x.startsWith('[')).length});
}
console.log(JSON.stringify(out));
"""


def test_it_needs_only_what_a_client_gets_and_changes_nothing_when_it_is_off():
    r = node("-e", LEAK % {"root": ROOT})
    assert r.returncode == 0, r.stderr
    games = json.loads(r.stdout)
    assert len(games) >= 4 and all(g["same"] and g["again"] and g["steps"] for g in games), games
    assert any(g["other"] for g in games) and sum(g["drawn"] for g in games) > 30, games


def test_the_sums_of_the_measurement():
    from scripts.netv2_deduce.measure import add, loss
    row = {"p": .5, "q": .8, "one": [.3, .2], "item": [.4, .9], "changed": True, "supported": True, "active": True, "why": None, "sources": ["heal"], "wrong": [], "disguise": False}
    t = Counter()
    add(t, [row, {**row, "active": False, "changed": False, "q": .5}, {**row, "q": 0.0, "wrong": ["heal"]}, {"lost": True}])
    assert (t["n"], t["lost"], t["active_n"], t["affected"], t["excluded"], t["wrong heal"]) == (3, 1, 2, 2, 1, 1)
    assert t["real moves gone"] == 0
    add(t, [{**row, "left": False}])
    assert t["real moves gone"] == 1
    t["p"], t["q"] = t["p"] - loss(.5), t["q"] - loss(.8)
    assert t["p"] == pytest.approx(3 * loss(.5)) and t["q"] == pytest.approx(loss(.8) + loss(.5) + loss(1e-6))


TWO = """
const {follow, Evidence} = require('%(root)s/scripts/netv2_deduce/evidence');
const start = '|gametype|singles\\n|player|p1|us||\\n|player|p2|them||\\n|gen|9', same = '|\\n|upkeep\\n|turn|3';
const one = item => [start, `|switch|p2a: Brambleghast|Brambleghast, L88, M|100/100\\n|-enditem|p2a: Brambleghast|${item}|[from] move: Knock Off|[of] p1a: Blissey`, same];
const store = new Map(), known = x => [...x.mons.values()].map(m => m.known), a = one('Leftovers'), b = [...one('Heavy-Duty Boots'), '|turn|4'];
const first = follow(store, '0|' + start, a, 0), before = known(first), again = follow(store, '0|' + start, a.slice(), 0) === first;
a.push('|turn|4'); const grown = follow(store, '0|' + start, a, 0), second = follow(store, '0|' + start, b, 0);
console.log(JSON.stringify({before, again, grown: grown === first && grown.messages.length, second: known(second), fresh: known(new Evidence(0).feed(b))}));
"""


def test_two_battles_that_begin_and_go_on_alike_are_not_mixed_up():
    """Two games against the same opponent: same first message, same last message read, another item in between. Until 2027-01-01 the second battle went on with the first one's story (found by Codex astra)."""
    r = node("-e", TWO % {"root": ROOT})
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["before"] == ["leftovers"] and got["again"] and got["grown"] == 4
    assert got["second"] == got["fresh"] == ["heavydutyboots"]
