// Is a rebuilt world (importer.js, worlds.js) in the same state as the real battle? Random games; every field that is public, or ours, is compared, for all Pokemon of our side and the
// seen ones of the other side. What the player cannot know (hidden items, abilities, moves, a sleep or confusion counter drawn at random) is left out.
//   [ONLY=Gardevoir,Gengar] node state_check.js GAMES SEED
'use strict';
const path = require('path');
const root = path.join(__dirname, '../..');
const {TrackedBattle} = require(path.join(root, 'scripts/netv2_early_turn/clone'));
const {Teams, PRNG} = require(path.join(root, 'fastenv/js/ps'));
const E = require(path.join(root, 'fastenv/js/encoder_v2'));
const host = require('./host');
E.setOwnTeraVisible(true);
const [games, seed] = [Number(process.argv[2]), Number(process.argv[3])], ONLY = (process.env.ONLY || '').split(',').filter(Boolean), F = 'gen9randombattle';
const named = p => !ONLY.length || ONLY.some(x => (p.species.name || p.species).startsWith(x));
const legal = t => { const m = new Uint8Array(E.nActions(9)); E.actionMask(t, m); return Array.from(m.keys()).filter(a => m[a]); };
const id = x => String(x && x.name || x && x.id || x || '').replace(/^\[\w+:(.*)\]$/, '$1').toLowerCase().replace(/[^a-z0-9]/g, '');
const tally = {};
const same = (what, x, y, where) => {
  const t = tally[what] = tally[what] || {right: 0, wrong: 0, ex: []};
  if (x === y) return void t.right++;
  t.wrong++; if (t.ex.length < 5) t.ex.push(`${where}: ${x} -> ${y}`);
};
const keys = o => Object.keys(o || {}).sort().join();
const ends = o => Object.entries(o || {}).map(([k, v]) => `${k}:${v.duration || 0}:${v.layers || 0}`).sort().join();
let missing = {}, worlds = 0;
for (let g = 0; g < games; g++) {
  const prng = new PRNG([seed, g, 1, 2]);
  const teams = [0, 1].map(k => { for (let n = 0; ; n++) { const t = Teams.generate(F, {seed: [seed, g, 5 + k, 6 + n]}); if (t.some(named)) return t; } });
  const run = new TrackedBattle(F, [seed, g, 3, 4], teams);
  for (let n = 0; n < 400 && !run.sim.ended; n++) {
    const sides = run.sim.pendingSides(), B = run.sim.battle;
    if (sides.length === 2 && run.sim.request(0).active && !B.sides.some(s => s.active[0].illusion || s.active[0].transformed)) {
      const focal = n % 2;
      host.roots.set('r', {kind: 'import', stream: run.streams[focal].slice(), focal});
      let w = null;
      try { w = host.handle('world', {id: 'w', root: 'r', seed: [g, n, 2, 2], worldSeed: [g, n, 1, 1]}); } catch (e) { const m = String(e.message).slice(0, 60); missing[m] = (missing[m] || 0) + 1; }
      if (w && w.sampled) {
        worlds++;
        const Q = JSON.parse(host.roots.get('w').state), real = JSON.parse(JSON.stringify(B.toJSON())), at0 = `g${g} t${B.turn}`;
        same('field: weather', `${real.field.weather}:${real.field.weatherState.duration || 0}`, `${Q.field.weather}:${Q.field.weatherState.duration || 0}`, at0);
        same('field: terrain', `${real.field.terrain}:${real.field.terrainState.duration || 0}`, `${Q.field.terrain}:${Q.field.terrainState.duration || 0}`, at0);
        same('field: rooms', ends(real.field.pseudoWeather), ends(Q.field.pseudoWeather), at0);
        B.sides.forEach((side, s) => {
          const who = s === focal ? 'own' : 'opp', R = real.sides[s], q0 = Q.sides[s];
          same(`${who}: side conditions`, ends(R.sideConditions), ends(q0.sideConditions), at0);
          same(`${who}: slot conditions`, (R.slotConditions || []).map(keys).join('/'), (q0.slotConditions || []).map(keys).join('/'), at0);
          same(`${who}: fainted count`, R.totalFainted, q0.totalFainted, at0);
          side.pokemon.forEach((p, i) => {
            if (p.illusion || p.transformed || (who === 'opp' && !run.trackers[focal].oppTeam.has(p.fullname))) return;
            const r = R.pokemon[i], q = q0.pokemon.find(x => id(x.name || x.set.name) === id(p.name)), at = `${at0} ${p.name}`, k = `${who} ${p.fainted ? 'fainted' : p.isActive ? 'active' : 'bench'}: `;
            if (!q) return same(k + 'present', true, false, at);
            same(k + 'fainted', !!r.fainted, !!q.fainted, at);
            same(k + 'times attacked', r.timesAttacked || 0, q.timesAttacked || 0, at);
            if (p.fainted) return;
            same(k + 'status', r.status || '', q.status || '', at);
            if (r.status === 'tox') same(k + 'toxic stage', r.statusState.stage, q.statusState.stage, at);
            same(k + 'tera', r.terastallized || '', q.terastallized || '', at);
            if (who === 'own') {
              for (const f of ['item', 'ability', 'baseAbility', 'hp', 'lastItem', 'ateBerry', 'itemKnockedOff']) same(k + f, r[f] || '', q[f] || '', at);
              for (const f of ['abilityState', 'itemState']) { const own = o => JSON.stringify(Object.entries(o || {}).filter(([a, v]) => !['id', 'target', 'effectOrder'].includes(a) && v).sort()); same(k + f, own(r[f]), own(q[f]), at); }
            }
            const slots = m => Object.fromEntries((m.moveSlots || []).map(x => [x.id, x])), a = slots(r), b = slots(q);
            for (const m of Object.keys(a)) {
              if (who === 'opp' && a[m].pp === a[m].maxpp) continue;  // not used, so perhaps not known
              same(k + 'power points', a[m].pp, b[m] ? b[m].pp : 'no move', `${at} ${m}`);
              if (p.isActive && who === 'own') same(k + 'disabled', !!a[m].disabled, !!(b[m] && b[m].disabled), `${at} ${m}`);
            }
            if (!p.isActive) return;
            same(k + 'boosts', JSON.stringify(r.boosts), JSON.stringify(q.boosts), at);
            const known = who === 'own' || id(r.item) === id(q.item), able = id(r.ability) === id(q.ability), drop = v => Object.keys(v || {}).filter(x => (known || x !== 'choicelock') && (able || x !== 'unburden')).sort();
            if (who === 'opp' && able) same(k + 'ability turned', JSON.stringify(['fallen', 'protean', 'libero'].map(f => r.abilityState[f] || 0)), JSON.stringify(['fallen', 'protean', 'libero'].map(f => q.abilityState[f] || 0)), at);
            same(k + 'volatiles', drop(r.volatiles).join(), drop(q.volatiles).join(), at);
            for (const v of Object.keys(r.volatiles || {})) {
              if (!q.volatiles[v]) continue;
              const x = r.volatiles[v], y = q.volatiles[v];
              if (!['confusion', 'lockedmove', 'partiallytrapped'].includes(v)) same(k + 'volatile durations', `${v}:${x.duration || 0}`, `${v}:${y.duration || 0}`, at);
              if (x.move !== undefined) same(k + 'volatile moves', `${v}:${id(x.move)}`, `${v}:${id(y.move)}`, at);
              for (const f of ['counter', 'layers', 'hp']) if (x[f] !== undefined) same(k + 'volatile counters', `${v}.${f}:${x[f]}`, `${v}.${f}:${y[f]}`, at);
            }
            same(k + 'last move failed', r.moveLastTurnResult === false, q.moveLastTurnResult === false, `${at} ${p.lastMove ? p.lastMove.id : ''} / ${B.log.slice(B.log.lastIndexOf('|turn|' + (B.turn - 1))).filter(x => !/^\|(t:|split|upkeep|turn|\||$)/.test(x) && x.length > 1).map(x => x.slice(1, 60)).join(' ; ').slice(0, process.env.LOG ? 700 : 0)}`);
            same(k + 'last move', id(r.lastMove), id(q.lastMove), at);
            for (const f of ['activeTurns', 'activeMoveActions', 'newlySwitched', 'usedItemThisTurn', 'trapped', 'addedType', 'hurtThisTurn', 'statsRaisedThisTurn', 'statsLoweredThisTurn', 'swordBoost', 'shieldBoost'])
              same(k + f, String(r[f] ?? ''), String(q[f] ?? ''), at);
          });
        });
      }
    }
    const s = sides[0], menu = legal(run.trackers[s]);
    run.sim.choose(s, E.actionToChoice(run.trackers[s], menu[Math.floor(prng.random() * menu.length)]));
  }
}
console.log(`${worlds} worlds; none: ${JSON.stringify(missing)}`);
for (const k of Object.keys(tally).sort()) { const t = tally[k]; console.log(`${t.wrong ? 'WRONG' : 'ok   '} ${k.padEnd(38)} ${String(t.wrong).padStart(6)} of ${t.wrong + t.right}  ${t.ex.join(' | ')}`); }
