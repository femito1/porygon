// Does a rebuilt world (importer.js, worlds.js) have the formes and Slow Start counts of the real battle? Random games of teams that hold one of ONLY. For each of these Pokemon
// that has been seen, active or on the bench: the forme it is in, the one it comes back in (base), the one it started the battle in (set), whether fainting gives that one back, its public description and types, and for the own side its stats, health and ability.
//   ONLY=Minior,Cramorant,Morpeko,Mimikyu,Eiscue,Meloetta,Regigigas,Palafin,Ogerpon,Terapagos node formes_check.js GAMES SEED
'use strict';
const path = require('path');
const root = path.join(__dirname, '../..');
const {TrackedBattle} = require(path.join(root, 'scripts/netv2_early_turn/clone'));
const {Teams, PRNG} = require(path.join(root, 'fastenv/js/ps'));
const E = require(path.join(root, 'fastenv/js/encoder_v2'));
const host = require('./host');
E.setOwnTeraVisible(true);
const [games, seed] = [Number(process.argv[2]), Number(process.argv[3])], ONLY = process.env.ONLY.split(','), F = 'gen9randombattle';
const named = p => ONLY.some(x => (p.species.name || p.species).startsWith(x));
const legal = t => { const m = new Uint8Array(E.nActions(9)); E.actionMask(t, m); return Array.from(m.keys()).filter(a => m[a]); };
const tally = {};
const bump = (k, example) => { const t = tally[k] = tally[k] || {n: 0, examples: []}; t.n++; if (example && t.examples.length < 4 && !t.examples.includes(example)) t.examples.push(example); };
for (let g = 0; g < games; g++) {
  const prng = new PRNG([seed, g, 1, 2]);
  const teams = [0, 1].map(k => { for (let n = 0; ; n++) { const t = Teams.generate(F, {seed: [seed, g, 5 + k, 6 + n]}); if (t.some(named)) return t; } });
  const run = new TrackedBattle(F, [seed, g, 3, 4], teams);
  for (let n = 0; n < 400 && !run.sim.ended; n++) {
    const sides = run.sim.pendingSides(), real = run.sim.battle.sides.map(s => s.active[0]);
    if (sides.length === 2 && run.sim.request(0).active && !real.some(p => p.illusion || p.transformed)) {
      const focal = n % 2;
      host.roots.set('r', {kind: 'import', stream: run.streams[focal].slice(), focal});
      let w = null;
      try { w = host.handle('world', {id: 'w', root: 'r', seed: [g, n, 2, 2], worldSeed: [g, n, 1, 1]}); } catch (e) { bump('no world: ' + String(e.message).slice(0, 60)); }
      if (w && w.sampled) {
        const sides2 = JSON.parse(host.roots.get('w').state).sides, id = x => String(x && x.name || x).replace(/^\[Species:(.*)\]$/, '$1').toLowerCase().replace(/[^a-z0-9]/g, '');
        run.sim.battle.sides.forEach((side, s) => side.pokemon.forEach(p => {
          if (!named(p) || p.illusion || p.transformed || (s !== focal && !run.trackers[focal].oppTeam.has(p.fullname))) return;
          const q = sides2[s].pokemon.find(x => id(x.name || x.set.name) === id(p.name)), who = `${s === focal ? 'own' : 'opponent'} ${p.fainted ? 'fainted' : p.isActive ? 'active' : 'bench'}`;
          if (!q) return bump(`${who}: MISSING`, p.name);
          const same = (what, x, y) => bump(`${who}: ${what} ${x === y ? 'right' : 'WRONG'}`, x === y ? null : `${p.name}${p.terastallized ? ' (tera)' : ''}: ${x} -> ${y}`);
          same('forme', id(p.species), id(q.species));
          same('description', p.details, q.details);
          if (p.fainted) return;
          same('base', id(p.baseSpecies), id(q.baseSpecies));
          same('set', id(p.set.species), id(q.set.species));
          same('gives back', !!p.formeRegression, !!q.formeRegression);
          same('types', p.types.join(), q.types.join());
          if (s === focal) {
            same('stats', JSON.stringify(p.storedStats), JSON.stringify(q.storedStats));
            same('base stats', JSON.stringify(p.baseStoredStats), JSON.stringify(q.baseStoredStats));
            same('health', `${p.hp}/${p.maxhp}/${p.baseMaxhp}`, `${q.hp}/${q.maxhp}/${q.baseMaxhp}`);
            same('ability', p.ability, q.ability);
          }
          if (p.isActive && p.ability === 'slowstart') same('Slow Start', p.abilityState.counter || 0, q.abilityState.counter || 0);
        }));
      }
    }
    const s = sides[0], menu = legal(run.trackers[s]);
    run.sim.choose(s, E.actionToChoice(run.trackers[s], menu[Math.floor(prng.random() * menu.length)]));
  }
}
for (const k of Object.keys(tally).sort()) console.log(k.padEnd(40), String(tally[k].n).padStart(6), tally[k].examples.join(' | '));
