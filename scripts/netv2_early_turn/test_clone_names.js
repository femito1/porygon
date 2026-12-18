'use strict';
// A position rebuilt from a real server's messages carries the players' names. A copy of a copy must still know them, or it cannot tell whose team is whose (found by netv2_again, 2026-12-18).
const assert = require('assert');
const path = require('path');
const {TrackedBattle} = require('./clone');
const FE = path.resolve(__dirname, '../../fastenv/js');
const {Teams} = require(path.join(FE, 'ps'));
const E = require(path.join(FE, 'encoder_v2'));

const play = (run, n) => {
  for (let k = 0; k < n && !run.sim.ended; k++) {
    for (const s of run.sim.pendingSides()) {
      const legal = E.validChoices(run.trackers[s]);
      assert(run.sim.choose(s, legal[(k * 13 + s * 7) % legal.length]));
    }
  }
};
const teams = [[1, 2, 3, 4], [5, 6, 7, 8]].map(seed => Teams.generate('gen9randombattle', {seed}));
const first = new TrackedBattle('gen9randombattle', [9, 10, 11, 12], teams);
play(first, 6);
const root = first.snapshot(), usernames = ['someone', 'someone else'];
root.streams = root.streams.map(x => x.map(m => m.replace(/^\|player\|p([12])\|[^|]+\|/gm, (_, n) => `|player|p${n}|${usernames[n - 1]}|`)));
assert(root.streams[0].some(m => m.includes('|player|p1|someone|')));
root.usernames = usernames;
const once = TrackedBattle.restore(root), twice = TrackedBattle.restore(TrackedBattle.restore(root).snapshot());
for (const run of [once, twice]) play(run, 60);
assert.equal(once.sim.turn, twice.sim.turn);
assert(twice.sim.turn > 10);
for (const s of [0, 1]) assert.deepStrictEqual(E.validChoices(once.trackers[s]), E.validChoices(twice.trackers[s]));
console.log('copy of a copy keeps the names: turn', twice.sim.turn);
