'use strict';
// How well do the two ways to draw the unseen Pokemon predict the real rest of a team? Real = teams of Showdown's generator, k of them seen (the lead first, as in a battle). No games, no network.
// node check.js TEAMS DRAWS
const {Teams, Dex, PRNG, toID} = require('../../fastenv/js/ps');
const {complete, splice} = require('../netv2_ledger/complete');
const [teams, draws] = process.argv.slice(2).map(Number), dex = Dex.forFormat('gen9randombattle');
const types = dex.types.names().filter(t => t !== 'Stellar');
const HAZ = ['stealthrock', 'spikes', 'toxicspikes', 'stickyweb'], OFF = ['rapidspin', 'defog', 'mortalspin', 'tidyup'];
/** what matters about a bench: types on it, types it is weak to or resists somewhere, hazards, removal */
function facts(sets) {
  const f = {};
  for (const t of types) {
    f['has ' + t] = sets.some(s => dex.species.get(s.species).types.includes(t));
    const e = sets.map(s => dex.getImmunity(t, dex.species.get(s.species)) ? dex.getEffectiveness(t, dex.species.get(s.species)) : -9);
    f['resists ' + t] = e.some(x => x < 0);
    f['two weak to ' + t] = e.filter(x => x > 0).length > 1;
  }
  f['sets hazards'] = sets.some(s => s.moves.some(m => HAZ.includes(toID(m))));
  f['removes hazards'] = sets.some(s => s.moves.some(m => OFF.includes(toID(m))));
  return f;
}
const legal = all => {  // two of a type, three weak to a type, one doubly weak
  const sp = all.map(s => dex.species.get(s.species));
  return types.every(t => sp.filter(s => s.types.includes(t)).length <= 2 && sp.filter(s => dex.getEffectiveness(t, s) > 0 && dex.getImmunity(t, s)).length <= 3 && sp.filter(s => dex.getEffectiveness(t, s) > 1).length <= 1);
};
const rng = new PRNG([1, 2, 3, 4]), rnd = () => rng.random(), words = () => [0, 1, 2, 3].map(() => Math.floor(rnd() * 0x10000));
const out = {};
for (let n = 0; n < teams; n++) {
  const team = Teams.generate('gen9randombattle', {seed: words()}), k = 1 + n % 5;
  const order = [team[0], ...team.slice(1).map(s => [rnd(), s]).sort((a, b) => a[0] - b[0]).map(x => x[1])];
  const seen = order.slice(0, k), truth = facts(order.slice(k)), o = out[k] ??= {n: 0, refused: 0, real: 0, A: {loss: {}, bad: 0, ms: 0}, B: {loss: {}, bad: 0, ms: 0}};
  o.n++; o.real += !legal(team);
  for (const [name, f] of [['A', () => splice(dex, seen, 6 - k, rnd)], ['B', () => { const r = complete(dex, seen, 6 - k, words()); if (!r) o.refused++; return r || splice(dex, seen, 6 - k, rnd); }]]) {
    const c = {}; const t0 = performance.now();
    for (let d = 0; d < draws; d++) {
      const x = f(); o[name].bad += !legal([...seen, ...x]);
      for (const [a, b] of Object.entries(facts(x))) c[a] = (c[a] || 0) + b;
    }
    o[name].ms += performance.now() - t0;
    for (const [a, b] of Object.entries(truth)) {
      const q = (c[a] + .5) / (draws + 1), g = a.startsWith('has') ? 'type on the bench' : a.startsWith('resists') ? 'resists a type' : a.startsWith('two') ? 'two weak to a type' : a;
      const l = o[name].loss[g] ??= []; l.push(-Math.log(b ? q : 1 - q));
    }
  }
}
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
for (const [k, o] of Object.entries(out)) {
  console.log(`${k} seen, ${o.n} teams: impossible teams drawn ${(100 * o.A.bad / o.n / draws).toFixed(1)}% before, ${(100 * o.B.bad / o.n / draws).toFixed(1)}% now (real teams ${(100 * o.real / o.n).toFixed(1)}%); refused ${(100 * o.refused / o.n / draws).toFixed(2)}%; ms per draw with the facts ${(o.A.ms / o.n / draws).toFixed(2)} ${(o.B.ms / o.n / draws).toFixed(2)}`);
  for (const g of Object.keys(o.A.loss)) {
    const a = o.A.loss[g], b = o.B.loss[g], w = a.length / o.n, d = []; for (let i = 0; i < a.length; i += w) d.push(mean(a.slice(i, i + w)) - mean(b.slice(i, i + w)));
    const m = mean(d), se = Math.sqrt(mean(d.map(x => (x - m) ** 2)) / d.length);
    console.log(`   ${g.padEnd(20)} log loss ${mean(a).toFixed(4)} -> ${mean(b).toFixed(4)}  better by ${(100 * m / mean(a)).toFixed(1)}% +- ${(196 * se / mean(a)).toFixed(1)}`);
  }
}
