'use strict';
// node random.js GAMES SEED [sources]: random play, every observation held against the real sets. For finding mistakes; random play says little about real games.
const {TrackedBattle} = require('../netv2_early_turn/clone');
const {Teams, PRNG} = require('../../fastenv/js/ps');
const {Evidence} = require('./evidence');
const {grade, loss} = require('./grade');

const [games, seed, only] = [Number(process.argv[2] || 50), Number(process.argv[3] || 1), process.argv[4]];
const rng = new PRNG([seed, 2, 3, 4]), why = new Map(), bad = [], tally = {}, sum = {p: 0, q: 0, i0: 0, i1: 0, n: 0, changed: 0};
let ms = 0, asked = 0, decisions = 0;
for (let g = 0; g < games; g++) {
  const F = 'gen9randombattle', run = new TrackedBattle(F, [seed, g, 1, 1], [1, 2].map(k => Teams.generate(F, {seed: [seed, g, 2, k]}))), ev = [0, 1].map(f => new Evidence(f, null, only ? only.split(',') : null)), told = new Set();
  for (let n = 0; n < 400 && !run.sim.ended; n++) {
    const sides = run.sim.pendingSides();
    for (const s of sides) {
      const r = run.sim.request(s);
      if (!r.active || r.forceSwitch || r.wait) continue;
      const t0 = process.hrtime.bigint(); ev[s].feed(run.streams[s]); ms += Number(process.hrtime.bigint() - t0) / 1e6; decisions++;
      for (const [key, m] of run.trackers[s].oppTeam) {  // an item that the usual draw knows must be known here too, unless it came from somebody else
        const y = ev[s].mons.get(key); if (!m.fainted && y && !y.off && !only && !run.sim.battle.sides[1 - s].pokemon.some(p => p.set.ability === 'Illusion' || p.set.ability === 'illusion') && y.item === 'orig' && m.item && m.item !== 'unknown_item' && y.known === null) { why.set('MISSED item', (why.get('MISSED item') || 0) + 1); if (process.env.MISS) console.log(g, s, key, m.item, y.known, run.sim.turn); }
      }
      for (const x of grade(run.sim.battle, run.trackers[s], s, ev[s])) {
        if (x.lost) continue;
        sum.n++; sum.p += loss(x.p); sum.q += loss(x.q); sum.i0 += x.item[0]; sum.i1 += x.item[1]; sum.changed += x.changed; why.set(x.why, (why.get(x.why) || 0) + 1);
        for (const k of x.sources) { const id = `${s}${x.key}${k}`; if (!told.has(id)) { told.add(id); (tally[k] ||= [0, 0])[0]++; } }
        for (const k of x.wrong) { const id = `${s}${x.key}${k}!`; if (!told.has(id) && !x.disguise) { told.add(id); tally[k][1]++; bad.push({g, side: s, key: x.key, k, turn: run.sim.turn, e: ev[s].mons.get(x.key).seen.filter(y => y.source === k).map(y => y.turn), set: run.sim.battle.sides[1 - s].pokemon.find(p => p.fullname === x.key).set}); } }
      }
    }
    for (const s of sides) {
      const r = run.sim.request(s), c = [];
      if (r.active && !r.forceSwitch) r.active[0].moves.forEach((m, i) => { if (!m.disabled) c.push(`move ${i + 1}`, `move ${i + 1}`, ...(r.active[0].canTerastallize ? [`move ${i + 1} terastallize`] : [])); });
      r.side.pokemon.forEach((p, i) => { if (!p.active && !p.condition.endsWith('fnt')) c.push(`switch ${i + 1}`); });
      if (!c.length || !run.sim.choose(s, c[Math.floor(rng.random() * c.length)])) run.sim.choose(s, 'default');
    }
  }
  if (process.env.SHOW && Number(process.env.SHOW) === g) for (const f of [0, 1]) require('fs').writeFileSync(`${process.env.OUT || '.'}/game-${g}-${f}.txt`, run.streams[f].filter(x => !x.startsWith('|request|')).join('\n'));
  for (const e of ev) for (const [k, n] of e.why) why.set(k, (why.get(k) || 0) + n);
}
console.log('source: Pokemon with it, of these the real set thrown out', JSON.stringify(tally));
console.log('moveset loss', (sum.p / sum.n).toFixed(4), '->', (sum.q / sum.n).toFixed(4), 'right item', (sum.i0 / sum.n).toFixed(3), '->', (sum.i1 / sum.n).toFixed(3), 'changed', (sum.changed / sum.n).toFixed(3), 'rows', sum.n, 'ms a decision', (ms / decisions).toFixed(2));
console.log([...why].sort((a, b) => b[1] - a[1]).slice(0, 40).map(x => x.join(': ')).join(' | '));
for (const b of bad.slice(0, 14)) console.log(JSON.stringify({...b, set: `${b.set.species} ${b.set.item} ${b.set.ability} ${b.set.moves}`}));
