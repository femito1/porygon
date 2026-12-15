'use strict';
// One simulated battle for mock_arena.py. stdout: {t: 'log'|'request'|'error'|'end', ...} for side 0; stdin: choices of side 0. Side 1 plays at random.
const {SimBattle} = require('../../fastenv/js/battle');
const {Teams} = require('../../fastenv/js/ps');
const seed = JSON.parse(process.argv[2]);
const out = o => process.stdout.write(JSON.stringify(o) + '\n');
const teams = [1, 2].map(i => Teams.generate('gen9randombattle', {seed: seed.map(x => (x * 31 + i) & 0xffff)}));
let foe = null;
const b = new SimBattle('gen9randombattle', seed, teams, {
  onLog(side, text) { if (!side) out({t: 'log', text}); },
  onRequest(side, req, json) { if (side) foe = req; else out({t: 'request', req: JSON.parse(json)}); },
  onError(side, text) { if (!side) out({t: 'error', text}); },
});
function reply() {
  while (!b.ended && b.pendingSides().includes(1)) {
    const n = foe.forceSwitch ? 0 : 1 + Math.floor(Math.random() * 4);
    if (!(n && b.choose(1, `move ${n}`))) b.choose(1, 'default');
  }
}
b.start(); reply();
require('node:readline').createInterface({input: process.stdin}).on('line', line => {
  b.choose(0, line); reply();
  if (b.ended) { out({t: 'end', winner: b.winner}); process.exit(0); }
});
