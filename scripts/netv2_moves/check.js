'use strict';
// Is our search told the hidden moves of the Pokemon it has seen, and nothing else (PREREG.md)? Random games; at joint requests the same world is drawn twice with the same dice, as usual and with know = 'moves':
// (1) a Pokemon that was told has exactly its real moves, and its set is one of the library with these moves; (2) no real item, ability or Tera type reaches the world because it is real: it fits what was shown and its share of
// right guesses is counted; (3) Pokemon that have not been seen are the same in both worlds; (4) our own view and requests are the same; (5) a Pokemon whose shape a disguised one wears is not told.
//   [ONLY=Zoroark,Ditto,Mew] node check.js GAMES SEED
const {TrackedBattle} = require('../netv2_early_turn/clone');
const {Teams, PRNG, toID} = require('../../fastenv/js/ps');
const E = require('../../fastenv/js/encoder_v2');
const host = require('../netv2_ledger/host');
const [games, seed0] = [Number(process.argv[2] || 20), Number(process.argv[3] || 1)], F = 'gen9randombattle', ONLY = (process.env.ONLY || '').split(',').filter(Boolean);
E.setOwnTeraVisible(true);
const tally = {}, bump = (k, n = 1) => { tally[k] = (tally[k] || 0) + n; }, examples = [];
const bad = (k, x) => { bump('WRONG: ' + k); if (examples.length < 8) examples.push(`${k}: ${x}`); };
const enc = t => { const o = E.allocate(E.fields(9), 1); E.encodeFields(t, o, 0); return JSON.stringify(Object.values(o).map(x => Array.from(x))); };
const act = (t, prng) => { const m = new Uint8Array(E.nActions(9)); E.actionMask(t, m); const legal = Array.from(m.keys()).filter(a => m[a]); return legal[Math.floor(prng.random() * legal.length)]; };
const named = p => ONLY.some(x => (p.species.name || p.species).startsWith(x));
const sorted = x => [...x].map(toID).sort().join();
for (let g = 0; g < games; g++) {
  const prng = new PRNG([seed0, g, 1, 2]);
  const teams = [0, 1].map(k => { for (let n = 0; ; n++) { const t = Teams.generate(F, {seed: [seed0, g, 5 + k, 6 + n]}); if (!ONLY.length || t.some(named)) return t; } });
  const run = new TrackedBattle(F, [seed0, g, 3, 4], teams), game = {run, rounds: 0, retries: [0, 0]};
  for (const p of teams.flat()) {  // how much of the generator's sets does the library know?
    const e = E.lib(9).species.get(E.setSpecies(9, toID(p.species)));
    bump(e && e.sets.some(x => sorted(x.moves) === sorted(p.moves)) ? 'library: has these moves' : 'library: lacks these moves');
  }
  for (let n = 0; n < 400 && !run.sim.ended; n++) {
    const sides = run.sim.pendingSides(), focal = n % 2, opp = 1 - focal, mons = run.sim.battle.sides[opp].pokemon;
    if (sides.length === 2 && run.sim.request(focal).active && prng.random() < 0.3) {
      host.roots.set('r', {kind: 'import', stream: run.streams[focal].slice(), focal});
      host.games.set('r', game);
      const make = know => { try { return host.handle('world', {id: 'w' + (know || ''), root: 'r', seed: [g, n, 2, 2], worldSeed: [g, n, 1, 1], ...(know ? {know} : {})}); } catch (e) { return {sampled: false, reason: 'error: ' + String(e.message).slice(0, 90)}; } };
      const a = make(), b = make('moves');
      bump('worlds');
      if (a.sampled !== b.sampled || a.reason !== b.reason) bad('one of the two worlds is missing', `${a.reason} / ${b.reason}`);
      if (a.sampled && b.sampled) {
        bump('worlds drawn');
        for (const x of b.untold || []) bump('untold: ' + x.replace(/of .* with/, 'of X with'));
        const [A, B] = ['w', 'wmoves'].map(k => TrackedBattle.restore(host.roots.get(k))), seen = run.trackers[focal].oppTeam, lib = E.lib(9);
        if (enc(A.trackers[focal]) !== enc(B.trackers[focal]) || enc(B.trackers[focal]) !== enc(run.trackers[focal])) bad('our own view', `${g} ${n}`);
        if (JSON.stringify(A.sim.request(focal)) !== JSON.stringify(B.sim.request(focal))) bad('our own request', `${g} ${n}`);
        const [sa, sb] = [A, B].map(r => r.sim.battle.sides[opp].pokemon), worn = mons.find(p => p.illusion), told = new Set();
        if (sa.length !== sb.length) bad('number of Pokemon', `${sa.length} ${sb.length}`);
        sb.forEach((q, i) => {
          const p = sa[i], real = mons.find(x => x.fullname === q.fullname), mon = [...seen].find(([k]) => k === q.fullname);
          if (p.fullname !== q.fullname) return bad('another Pokemon', `${p.fullname} ${q.fullname}`);
          if (!mon) return JSON.stringify(p.set) === JSON.stringify(q.set) ? bump('unseen: the same in both') : bad('an unseen Pokemon differs', q.fullname);
          if (mon[1].fainted) return;
          bump('seen and alive');
          const v = E.oppView(run.trackers[focal], mon[1]), e = lib.species.get(E.setSpecies(9, mon[1].species)), right = real && sorted(q.set.moves) === sorted(real.set.moves);
          if (!e.sets.some(x => sorted(x.moves) === sorted(q.set.moves))) bad('moves of no set', `${q.fullname} ${q.set.moves}`);
          if (!v.revealed.every(m => real.set.moves.map(toID).includes(m))) bump('a borrowed move was shown: must not be told');  // `resample` counts it as untold
          if (worn && worn.illusion.fullname === q.fullname) return bump(JSON.stringify(q.set) === JSON.stringify(p.set) ? 'worn by a disguise: not told' : 'WRONG: worn by a disguise, but told');
          bump(right ? 'real moves in the told world' : 'other moves in the told world'); if (sorted(p.set.moves) === sorted(real.set.moves)) bump('real moves in the usual world');
          if (right) { told.add(q.fullname); if (JSON.stringify([q.baseMoveSlots.map(m => m.id).sort()]) !== JSON.stringify([q.set.moves.map(toID).sort()])) bad('move slots', q.fullname); }
          if (v.item === null && mon[1].item === 'unknown_item') { bump('item hidden'); if (toID(p.set.item) === toID(real.set.item)) bump('item right, usual world'); if (toID(q.set.item) === toID(real.set.item)) bump('item right, told world'); }
          if (!q.terastallized) { bump('Tera type hidden'); if (p.teraType === real.set.teraType) bump('Tera type right, usual world'); if (q.teraType === real.set.teraType) bump('Tera type right, told world'); }
        });
        if ((b.told || []).length > [...seen.values()].filter(m => !m.fainted).length) bad('told more than were seen', `${b.told}`);
        bump('told', (b.told || []).length); bump('told: with a hidden move', (b.told || []).filter(x => x > 0).length);
        const copy = B; for (let m = 0; m < 1500 && !copy.sim.ended; m++) host.submit({run: copy, rounds: 0, retries: [0, 0]}, copy.sim.pendingSides().map(side => ({side, action: act(copy.trackers[side], prng)})), false);
        bump(copy.sim.ended ? 'told world played to its end' : 'WRONG: unfinished');
      } else bump('no world: ' + b.reason);
      host.games.delete('r');
    }
    host.submit(game, sides.map(side => ({side, action: act(run.trackers[side], prng)})), false);
  }
}
for (const [k, n] of Object.entries(tally).sort()) console.log(k.padEnd(70), n);
for (const x of examples) console.log('  ' + x);
process.exit(Object.keys(tally).some(k => k.startsWith('WRONG')) ? 1 : 0);
