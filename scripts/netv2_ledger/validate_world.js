'use strict';
// Are sampled worlds sound? Random self-play; at joint requests (and at replacements after a faint) sample a world, then check that (1) a battle
// restored from it gives both players the same views and requests as the world itself, (2) random play from it to the end raises
// no error.   node validate_world.js GAMES SEED
const {TrackedBattle} = require('../netv2_early_turn/clone');
const {Teams, PRNG} = require('../../fastenv/js/ps');
const E = require('../../fastenv/js/encoder_v2');
const {isDeepStrictEqual} = require('node:util');
const host = require('./host');
const F = 'gen9randombattle';
const [games, seed0] = [Number(process.argv[2] || 30), Number(process.argv[3] || 1)];
E.setOwnTeraVisible(true);
const tally = new Map(), bump = k => tally.set(k, (tally.get(k) || 0) + 1);
const enc = t => { const o = E.allocate(E.fields(9), 1); E.encodeFields(t, o, 0); return JSON.stringify(Object.values(o).map(x => Array.from(x))); };
function act(tracker, prng) {
  const mask = new Uint8Array(E.nActions(9)); E.actionMask(tracker, mask);
  const legal = Array.from(mask.keys()).filter(a => mask[a]);
  return legal[Math.floor(prng.random() * legal.length)];
}
for (let g = 0; g < games; g++) {
  const prng = new PRNG([seed0, g, 1, 2]);
  const run = new TrackedBattle(F, [seed0, g, 3, 4], [0, 1].map(k => Teams.generate(F, {seed: [seed0, g, 5 + k, 6]})));
  const game = {run, rounds: 0, retries: [0, 0]};
  for (let n = 0; n < 400 && !run.sim.ended; n++) {
    const sides = run.sim.pendingSides();
    const focal = sides[Math.floor(prng.random() * sides.length)], req = run.sim.request(focal);
    const ok = req.active ? sides.length === 2 : req.forceSwitch && req.side.pokemon[0].condition.endsWith(' fnt');
    if (ok && prng.random() < 0.15) {
      bump('roots');
      host.roots.set('r', {kind: 'import', stream: run.streams[focal].slice(), focal});
      const ws = [g, n, 1, 1], s = [g, n, 2, 2];
      try {
        const w = host.handle('world', {id: 'w', root: 'r', seed: s, worldSeed: ws});
        if (!w.sampled) { bump('not sampled'); continue; }
        bump('worlds');
        const root = host.roots.get('w'), copy = TrackedBattle.restore(root);
        if (enc(copy.trackers[focal]) !== enc(run.trackers[focal])) bump('focal view differs from the real one');
        if (w.obs && JSON.stringify(Object.values(w.obs)) !== enc(copy.trackers[1 - focal])) bump('opposing view changes on restore');
        if (!isDeepStrictEqual(JSON.parse(JSON.stringify(copy.sim.battle)), JSON.parse(root.state))) bump('state changes on restore');
        const fork = {run: copy, rounds: 0, retries: [0, 0]};
        for (let m = 0; m < 1500 && !copy.sim.ended; m++) host.submit(fork, copy.sim.pendingSides().map(side => ({side, action: act(copy.trackers[side], prng)})), false);
        bump(copy.sim.ended ? 'played to the end' : 'unfinished');
      } catch (e) { bump('error: ' + String(e.message).slice(0, 100)); if (process.env.TRACE) console.error(e.stack); }
    }
    host.submit(game, sides.map(side => ({side, action: act(run.trackers[side], prng)})), false);
  }
}
console.log(Object.fromEntries([...tally].sort((a, b) => b[1] - a[1])));
