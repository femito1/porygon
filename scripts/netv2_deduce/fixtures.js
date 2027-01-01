'use strict';
// Small battles with given teams: each rule of evidence.js fires where it should, and keeps quiet where it may not speak. node fixtures.js : one line "ok NAME" for each, or "WRONG NAME: ..." and exit code 1. Used by tests/test_deduce.py.
const {TrackedBattle} = require('../netv2_early_turn/clone');
const {Evidence} = require('./evidence');
const E = require('../../fastenv/js/encoder_v2');
const {Dex, toID} = require('../../fastenv/js/ps');

const spread = a => ({hp: a[0], atk: a[1], def: a[2], spa: a[3], spd: a[4], spe: a[5]});
/** A set of the library for `species` with this item (and ability, and moves). */
function set(species, item, {ability = null, moves = [], not = [], tera = 'Normal', ...more} = {}) {
  const e = E.lib(9).species.get(species), s = e.sets.find(x => x.item === item && (!ability || x.ability === ability) && moves.every(m => x.moves.includes(m)) && !not.some(m => x.moves.includes(m)));
  if (!s) throw new Error(`no set of ${species} with ${item} ${ability} ${moves}`);
  return {name: Dex.species.get(species).name, species: Dex.species.get(species).name, level: e.level, gender: 'N', moves: s.moves.slice(), ability: s.ability, item: s.item, teraType: tera, evs: spread(s.evs), ivs: spread(s.ivs), ...more};
}
const plain = (species, moves, more = {}) => ({name: species, species, level: 80, gender: 'N', moves, ability: 'pressure', item: '', teraType: 'Normal', evs: spread(Array(6).fill(85)), ivs: spread(Array(6).fill(31)), ...more});
/** Play `turns` ([ours, theirs] each) and return the evidence about their Pokemon as we see it. */
function play(ours, theirs, turns, seed = 1) {
  const run = new TrackedBattle('gen9randombattle', [seed, 2, 3, 4], [ours, theirs]);
  for (const t of turns) t.forEach((c, s) => { if (c && !run.sim.choose(s, c)) throw new Error(`refused: ${s} ${c} at turn ${run.sim.turn}: ${run.streams[s].at(-1)}`); });
  const x = new Evidence(0).feed(run.streams[0]);
  const of = n => [...x.mons.values()].find(y => y.key.startsWith('p2') && y.species && E.setSpecies(9, toID(y.species)) === n);
  return {run, x, of, items: n => new Set(x.left(of(n)).map(s => s.item)), sources: n => of(n).seen.map(y => y.source)};
}
let wrong = 0;
function check(name, f) { let r; try { r = f(); } catch (e) { r = String(e.stack).slice(0, 400); } if (r === true) console.log('ok ' + name); else { wrong++; console.log(`WRONG ${name}: ${r}`); } }
const all = (...x) => { const i = x.findIndex(y => !y); return i < 0 || `condition ${i + 1}`; };
const lib = sp => new Set(E.lib(9).species.get(sp).sets.map(s => s.item));
const m = (s, x) => 'move ' + (s.moves.map(toID).indexOf(x) + 1);

const wall = plain('Blissey', ['splash', 'stealthrock', 'knockoff', 'trick'], {ability: 'naturalcure'}), dummy = plain('Chansey', ['splash']);
check('no damage from Stealth Rock: Heavy-Duty Boots', () => { const s = set('moltres', 'heavydutyboots'), r = play([wall], [dummy, s], [['move 2', 'move 1'], ['move 1', 'switch 2'], ['move 1', m(s, s.moves[0])]]); return all([...r.items('moltres')].join() === 'heavydutyboots'); });
check('damage from Stealth Rock: no Boots', () => { const sp = [...E.lib(9).species].find(([k, e]) => lib(k).has('heavydutyboots') && lib(k).has('leftovers') && e.sets.every(s => s.ability !== 'magicguard'))[0], s = set(sp, 'leftovers'), r = play([wall], [dummy, s], [['move 2', 'move 1'], ['move 1', 'switch 2']]); return all(!r.items(sp).has('heavydutyboots'), r.items(sp).size > 0, r.sources(sp).includes('hazard')); });
check('Magic Guard is not taken for Boots', () => { const s = set('clefable', [...lib('clefable')].find(x => x !== 'heavydutyboots' && E.lib(9).species.get('clefable').sets.some(y => y.item === x && y.ability === 'magicguard')), {ability: 'magicguard'}), r = play([wall], [dummy, s], [['move 2', 'move 1'], ['move 1', 'switch 2'], ['move 1', 'switch 2']]); return all(r.items('clefable').has(s.item)); });
const pair = sp => E.lib(9).species.get(sp).sets;
const hitter = plain('Regieleki', ['tackle', 'splash', 'healblock', 'dragontail'], {ability: 'transistor', level: 50});
check('hurt and no Leftovers', () => { const sp = [...E.lib(9).species].find(([k, e]) => lib(k).has('leftovers') && lib(k).has('lifeorb') && e.sets.every(s => !['regenerator', 'magicguard'].includes(s.ability)) && Dex.species.get(k).num < 400 && !Dex.species.get(k).types.includes('Ghost'))[0], s = set(sp, 'lifeorb'), t = set(sp, 'leftovers');
  const quiet = {...s, moves: ['splash', ...s.moves.slice(1)]}, rest = {...t, moves: ['splash', ...t.moves.slice(1)]}, r = play([hitter], [quiet], [['move 1', 'move 1']]), q = play([hitter], [rest], [['move 1', 'move 1']]), full = play([hitter], [quiet], [['move 2', 'move 1']]), blocked = play([hitter], [rest], [['move 3', 'move 1'], ['move 1', 'move 1'], ['move 1', 'move 1']]);
  return all(r.sources(sp).includes('heal'), q.of(sp).known === 'leftovers', !full.sources(sp).includes('heal'), !blocked.sources(sp).includes('heal')); });
check('no recoil: no Life Orb; recoil: Life Orb', () => { const s = set('gengar', 'choicespecs', {moves: ['sludgewave']}), t = set('gengar', 'lifeorb', {moves: ['sludgewave']}), r = play([wall], [s], [['move 1', m(s, 'sludgewave')]]), q = play([wall], [t], [['move 1', m(t, 'sludgewave')]]); return all(r.sources('gengar').includes('orb'), !r.items('gengar').has('lifeorb'), r.items('gengar').has('choicespecs'), q.of('gengar').known === 'lifeorb'); });
check('an attack without effect says nothing about Life Orb', () => { const s = set('gengar', 'lifeorb', {moves: ['sludgewave']}), steel = plain('Registeel', ['splash'], {ability: 'clearbody'}), r = play([steel], [s], [['move 1', m(s, 'sludgewave')]]); return all(!r.sources('gengar').includes('orb')); });
check('Sheer Force hides the recoil', () => { const sp = [...E.lib(9).species].find(([, e]) => e.sets.some(s => s.ability === 'sheerforce' && s.item === 'lifeorb'))[0], s = set(sp, 'lifeorb', {ability: 'sheerforce'}), mv = s.moves.find(x => Dex.moves.get(x).secondaries && Dex.moves.get(x).accuracy === 100 && Dex.moves.get(x).category !== 'Status'), r = play([wall], [s], [['move 1', m(s, mv)]]); return all(!!mv, r.items(sp).has('lifeorb')); });
check('two moves in one stay: no Choice item; not across a switch', () => { const s = set('gengar', 'lifeorb', {moves: ['sludgewave', 'shadowball']}), sp = {...s, item: 'focussash'}, two = plain('Registeel', ['splash'], {ability: 'clearbody'}), r = play([two], [sp, dummy], [['move 1', m(s, 'sludgewave')], ['move 1', m(s, 'shadowball')]]), q = play([two], [sp, dummy], [['move 1', m(s, 'sludgewave')], ['move 1', 'switch 2'], ['move 1', 'switch 2'], ['move 1', m(s, 'shadowball')]]); return all(r.sources('gengar').includes('choice'), !r.items('gengar').has('choicespecs'), !q.sources('gengar').includes('choice')); });
check('the item it came with stays known after Knock Off and after Trick', () => { const s = set('gengar', 'choicespecs'), r = play([wall], [{...s, moves: ['splash', ...s.moves.slice(1)]}], [['move 3', 'move 1']]), own = {...wall, item: 'leftovers'}, q = play([own], [{...s, moves: ['splash', ...s.moves.slice(1)]}], [['move 4', 'move 1'], ['move 1', 'move 1']]);
  return all(r.of('gengar').known === 'choicespecs', r.of('gengar').item === 'none', q.of('gengar').known === 'choicespecs', q.of('gengar').item === 'foreign'); });
check('an item that was handed over is not taken for its own, and breaks the other rules', () => { const s = set('gengar', 'lifeorb', {moves: ['sludgewave', 'shadowball']}), own = {...wall, item: 'choicescarf'}, t = {...s, item: ''}, r = play([own], [t], [['move 4', m(s, 'sludgewave')], ['move 1', m(s, 'sludgewave')]]); return all(r.of('gengar').known === null, r.of('gengar').item === 'foreign'); });
check('the slower one moves first: Choice Scarf', () => { const sp = [...E.lib(9).species].find(([k, e]) => lib(k).has('choicescarf') && lib(k).size > 1 && Dex.species.get(k).baseStats.spe < 110 && e.sets.some(s => s.item === 'choicescarf' && s.moves.some(x => Dex.moves.get(x).accuracy === 100 && !Dex.moves.get(x).priority && Dex.moves.get(x).category !== 'Status')))[0];
  const s = set(sp, 'choicescarf'), mv = s.moves.find(x => Dex.moves.get(x).accuracy === 100 && !Dex.moves.get(x).priority && Dex.moves.get(x).category !== 'Status');
  const ours = plain('Blissey', ['splash'], {ability: 'naturalcure', level: 100}), run = play([ours], [s], [['move 1', m(s, mv)]]), stat = run.run.sim.battle.sides[1].active[0].storedStats.spe;
  // ours between its plain speed and 1.5 times that
  const mine = [...Array(100)].map((_, i) => i + 1).map(level => plain('Ninjask', ['splash'], {ability: 'infiltrator', level})).find(x => { const v = Math.floor((2 * 160 + 31 + 21) * x.level / 100) + 5; return v > stat && v < 1.5 * stat; });
  const r = play([mine, dummy], [s], [['move 1', m(s, mv)]]), para = play([mine, dummy], [{...s, item: 'leftovers', moves: ['thunderwave', ...s.moves.slice(1)]}], [['move 1', 'move 1']]);
  return all(mine, r.sources(sp).includes('order') || `${sp} ${stat} ${JSON.stringify([...r.x.why])}`, [...r.items(sp)].join() === 'choicescarf', !para.items(sp).has('choicescarf')); });
check('damage tells a Choice Band from no band', () => { const sp = [...E.lib(9).species].find(([k, e]) => lib(k).has('choiceband') && lib(k).size > 1 && e.sets.some(s => s.item === 'choiceband' && s.moves.includes('earthquake')) && e.sets.some(s => s.item !== 'choiceband' && s.item !== 'lifeorb' && s.moves.includes('earthquake')))[0];
  const s = set(sp, 'choiceband', {moves: ['earthquake']}), o = E.lib(9).species.get(sp).sets.find(x => x.item !== 'choiceband' && x.item !== 'lifeorb' && x.moves.includes('earthquake')).item, t = set(sp, o, {moves: ['earthquake']}), big = plain('Blissey', ['splash'], {ability: 'naturalcure', level: 100});
  const r = play([big], [s], [['move 1', m(s, 'earthquake')]]), q = play([big], [t], [['move 1', m(t, 'earthquake')]]);
  return all(r.sources(sp).includes('damage'), r.items(sp).has('choiceband'), !r.items(sp).has(o) || `${sp} ${o} ${[...r.items(sp)]}`, !q.items(sp).has('choiceband'), q.items(sp).has(o)); });
check('a disguise: nothing of that stay is kept', () => { const z = {...plain('Zoroark', ['nightslash', 'flamethrower', 'splash'], {ability: 'illusion', level: 83}), item: 'choiceband'}, s = set('gengar', 'choicespecs'), r = play([plain('Blissey', ['splash', 'tackle'], {ability: 'naturalcure', level: 100})], [z, dummy, s], [['move 1', 'move 1'], ['move 2', 'move 1']]), g = r.x.mons.get('p2: Gengar'); return all(g, g.seen.length === 0, r.x.mons.get('p2: Zoroark').off === 'a disguise'); });
check('the draw: 95% by the evidence, 5% as usual, and as usual when no set is left', () => { const s = set('gengar', 'choicespecs', {moves: ['sludgewave']}), r = play([wall], [s], [['move 1', m(s, 'sludgewave')]]), sets = pair('gengar'), g = r.of('gengar'), v = {revealed: ['sludgewave'], ability: null, item: null, tera: null}, pool = sets.filter(x => x.moves.includes('sludgewave')), w = r.x.weigh(g.key, sets, pool, v);
  const sum = w.weights.reduce((a, b) => a + b, 0), out = w.sets.reduce((a, x, i) => a + (x.item === 'lifeorb' ? w.weights[i] : 0), 0), usual = pool.filter(x => x.item === 'lifeorb').reduce((a, x) => a + x.n, 0) / pool.reduce((a, x) => a + x.n, 0);
  g.seen.push({source: 'heal', ok: () => false}); const none = r.x.weigh(g.key, sets, pool, v);
  return all(w.why === null, Math.abs(sum - 1) < 1e-9, Math.abs(out - .05 * usual) < 1e-9, usual > 0, none.why === 'no set is left', none.sets === pool, none.weights.every((x, i) => x === pool[i].n)); });
process.exit(wrong ? 1 : 0);
