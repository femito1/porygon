'use strict';
// How well does the evidence of evidence.js describe the real sets? For one player's view of a battle: the chances of the sets as they are drawn now (p) and with DEDUCE (q), against the real ones. Evaluation only: it reads the simulator.
const E = require('../../fastenv/js/encoder_v2');
const {toID} = require('../../fastenv/js/ps');

const FLOOR = 1e-6;
const key4 = moves => [...moves].map(toID).sort().join();

/** One row for each living opposing Pokemon that has been seen. `evidence`: of the player `focal`; `t`: its tracker. */
function grade(battle, t, focal, evidence) {
  const rows = [], side = battle.sides[1 - focal];
  for (const [key, mon] of t.oppTeam) {
    if (mon.fainted) continue;
    const p = side.pokemon.find(x => x.fullname === key), e = E.lib(9).species.get(E.setSpecies(9, mon.species));
    if (!p || !e || !e.sets.length) { rows.push({key, lost: true}); continue; }
    const v = E.oppView(t, mon), pool = E.consistentRevealed(e.sets, v.revealed, v.ability, v.item, v.tera);
    const w = evidence.weigh(key, e.sets, pool, v), N = pool.reduce((a, s) => a + s.n, 0), W = w.weights.reduce((a, x) => a + x, 0);
    const now = new Map(), then = new Map(), one = [new Map(), new Map()];
    const add = (m, k, x) => m.set(k, (m.get(k) || 0) + x);
    for (const s of pool) { add(now, key4(s.moves), s.n / N); for (const m of s.moves) add(one[0], m, s.n / N); }
    w.sets.forEach((s, i) => { add(then, key4(s.moves), w.weights[i] / W); for (const m of s.moves) add(one[1], m, w.weights[i] / W); });
    const real = p.set, moves = real.moves.map(toID), truth = key4(moves);
    const single = m => {  // log loss of "has it this move?", over every move it could still hide
      let t = 0, n = 0;
      for (const x of new Set([...one[0].keys(), ...one[1].keys(), ...moves])) {
        if (v.revealed.includes(x)) continue;
        const q = Math.min(1 - FLOOR, Math.max(FLOOR, m.get(x) || 0)); n++;
        t -= Math.log(moves.includes(x) ? q : 1 - q);
      }
      return n ? t / n : 0;
    };
    const m = evidence.mons.get(key), same = s => key4(s.moves) === truth && s.item === toID(real.item) && s.ability === toID(real.ability) && ['hp', 'atk', 'def', 'spa', 'spd', 'spe'].every((k, i) => (real.evs[k] ?? 0) === s.evs[i]);
    const inPool = pool.some(s => key4(s.moves) === truth), set = {moves, item: toID(real.item), ability: toID(real.ability), evs: ['hp', 'atk', 'def', 'spa', 'spd', 'spe'].map(k => real.evs[k]), ivs: ['hp', 'atk', 'def', 'spa', 'spd', 'spe'].map(k => real.ivs[k]), tera: toID(real.teraType)};
    const wrong = m ? [...new Set([...m.seen.filter(x => !x.ok(set)).map(x => x.source), ...(m.known !== null && m.known !== set.item ? ['item'] : [])])] : [];
    const left = (w.good ? [...w.good] : pool).some(s => key4(s.moves) === truth);  // can the filtered sets, before the ordinary 5% come back, still give the real moves?
    rows.push({left, key, species: p.species.id, active: p.isActive, p: now.get(truth) || 0, q: then.get(truth) || 0, one: [single(one[0]), single(one[1])], hidden: 4 - v.revealed.length, changed: w.why === null, why: w.why,
      sources: m ? [...new Set([...m.seen.map(x => x.source), ...(m.known !== null ? ['item'] : [])])] : [], wrong, supported: inPool, disguise: !!(p.illusion || side.pokemon.some(x => toID(x.set.ability) === 'illusion')), item: [pool.filter(s => s.item === set.item).reduce((a, s) => a + s.n, 0) / N, w.sets.reduce((a, s, i) => a + (s.item === set.item ? w.weights[i] : 0), 0) / W], whole: e.sets.some(same)});
  }
  return rows;
}
const loss = x => -Math.log(Math.max(FLOOR, x));
module.exports = {grade, loss, FLOOR};
