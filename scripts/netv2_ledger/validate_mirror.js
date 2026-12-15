'use strict';
// Does the rebuilt opposing view match the real one? Random self-play; at joint requests build the other player's stream from one player's
// stream plus the TRUE request, and compare the encoder's output with that of the other player's real tracker, field by field.
//   node validate_mirror.js GAMES SEED
const {TrackedBattle} = require('../netv2_early_turn/clone');
const {Teams, PRNG} = require('../../fastenv/js/ps');
const {SideTracker} = require('../../fastenv/js/tracker');
const E = require('../../fastenv/js/encoder_v2');
const {mirror, maxima} = require('./mirror');

const F = 'gen9randombattle';
const [games, seed0] = [Number(process.argv[2] || 50), Number(process.argv[3] || 1)];
E.setOwnTeraVisible(true);
const tally = new Map();
const bump = k => tally.set(k, (tally.get(k) || 0) + 1);
function view(t) { const o = E.allocate(E.fields(9), 1); E.encodeFields(t, o, 0); return o; }
function randomChoice(req, prng) {
  const bench = req.side.pokemon.map((p, i) => [p, i]).filter(([p]) => !p.active && !p.condition.endsWith(' fnt'));
  const any = x => x[Math.floor(prng.random() * x.length)];
  if (req.forceSwitch) return bench.length ? `switch ${any(bench)[1] + 1}` : 'pass';
  const a = req.active[0], moves = a.moves.map((m, i) => [m, i]).filter(([m]) => !m.disabled);
  if (bench.length && !a.trapped && prng.random() < 0.2) return `switch ${any(bench)[1] + 1}`;
  if (!moves.length) return 'default';
  return `move ${any(moves)[1] + 1}${a.canTerastallize && prng.random() < 0.1 ? ' terastallize' : ''}`;
}
let roots = 0, exact = 0;
for (let g = 0; g < games; g++) {
  const prng = new PRNG([seed0, g, 3, 4]);
  const run = new TrackedBattle(F, [seed0, g, 1, 2], [0, 1].map(k => Teams.generate(F, {seed: [seed0, g, 10 + k, 5]})));
  for (let n = 0; n < 400 && !run.sim.ended; n++) {
    const sides = run.sim.pendingSides();
    if (sides.length === 2 && sides.every(s => run.sim.request(s).active) && prng.random() < 0.3) {
      for (const focal of [0, 1]) {
        const opp = 1 - focal;
        roots++;
        let diff = [];
        try {
          const t = new SideTracker({format: F, side: opp});
          for (const m of mirror(run.streams[focal], focal, run.sim.request(opp), maxima(run.sim.battle.sides[opp]), run.trackers[opp].teamIdents())) t.onLog(m);
          const a = view(run.trackers[opp]), b = view(t);
          // team order may differ: the action mask and the per-Pokemon rows are compared in the real tracker's order
          const ia = run.trackers[opp].teamIdents(), ib = t.teamIdents(), oa = run.trackers[opp].opponentIdents(), ob = t.opponentIdents();
          if (ia.join() !== ib.join()) diff.push('own order');
          if (oa.join() !== ob.join()) diff.push('opp order');
          if (!diff.length) for (const k of Object.keys(a)) {
            if (a[k].length !== b[k].length || a[k].some((x, i) => Math.abs(x - b[k][i]) > 1e-6)) {
              diff.push(k);
              if (process.env.SHOW === k) console.error(g, run.sim.turn, k, a[k].map((x, i) => [i, x, b[k][i]]).filter(Boolean).length,
                Array.from(a[k]).map((x, i) => [i, x, b[k][i]]).filter(([, x, y]) => Math.abs(x - y) > 1e-6).slice(0, 6).join(' ; '));
            }
          }
        } catch (e) { diff = ['threw ' + String(e).slice(0, 80)]; }
        if (!diff.length) exact++;
        for (const k of diff) bump(k);
      }
    }
    for (const s of sides) if (!run.sim.choose(s, randomChoice(run.sim.request(s), prng))) run.sim.choose(s, 'default');
  }
}
console.log(JSON.stringify({games, roots, exact, share: exact / roots, differing: Object.fromEntries([...tally].sort((a, b) => b[1] - a[1]))}, null, 1));
