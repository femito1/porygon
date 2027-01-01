'use strict';
// Honest worlds: the opponent's hidden information redrawn from what one side has seen. Research only.
const assert = require('node:assert/strict');
const {Teams, Pokemon, toID} = require('../../fastenv/js/ps');
const E = require('../../fastenv/js/encoder_v2');
const {complete} = require('./complete');

const FORMAT = 'gen9randombattle';
const KM = 24;

function draw(prng, weights) {
  const total = weights.reduce((a, b) => a + b, 0);
  assert(total > 0, 'nothing to draw');
  let r = prng.random() * total;
  for (let i = 0; i < weights.length; i++) if ((r -= weights[i]) < 0) return i;
  return weights.length - 1;
}

function rebuildMoves(battle, p, moves, revealed) {
  // Only publicly revealed moves keep their slot (PP, disabled flags); the rest start fresh.
  const old = new Map(p.baseMoveSlots.filter(slot => revealed.has(slot.id) || (slot.id === 'hiddenpower' &&
    [...revealed].some(r => r.startsWith('hiddenpower')))).map(slot => [slot.id, slot]));
  p.set.moves = moves.slice();
  p.baseMoveSlots = [];
  for (const id of moves) {
    let move = battle.dex.moves.get(id);
    if (!move.id) continue;
    if (move.id === 'hiddenpower' && move.type !== 'Normal') {
      p.set.hpType = move.type;
      p.hpType = move.type;
      move = battle.dex.moves.get('hiddenpower');
    }
    if (old.has(move.id)) { p.baseMoveSlots.push(old.get(move.id)); continue; }
    const pp = battle.calculatePP(move, move.noPPBoosts ? 0 : 3);
    p.baseMoveSlots.push({move: move.name, id: move.id, pp, maxpp: pp, target: move.target, disabled: false,
      disabledSource: '', used: false});
  }
  if (!p.transformed) p.moveSlots = p.baseMoveSlots.slice();
}

/** Exact HP consistent with a displayed percentage (Showdown rounds up: 1% means 1..max/100). */
function hpInBucket(frac, maxhp, prng) {
  const pct = Math.round(frac * 100);
  if (pct >= 100) return maxhp;
  const lo = Math.floor((pct - 1) * maxhp / 100) + 1, hi = Math.max(lo, Math.floor(pct * maxhp / 100));
  return Math.max(1, Math.min(maxhp, lo + Math.floor(prng.random() * (hi - lo + 1))));
}

function restat(battle, p) {
  if (p.transformed || p.species.maxHP) return;
  const stats = battle.spreadModify(p.species.baseStats, p.set);
  if (p.maxhp !== stats.hp && p.hp > 0) p.hp = Math.max(1, Math.min(stats.hp, Math.round(p.hp * stats.hp / p.maxhp)));
  p.maxhp = p.baseMaxhp = stats.hp;
  p.baseStoredStats = stats;
  for (const k of ['atk', 'def', 'spa', 'spd', 'spe']) p.storedStats[k] = stats[k];
  p.speed = p.storedStats.spe;
}

/** Redraw side `opp`'s hidden information in `battle` from tracker `t` (the other side's view). `keepFainted`: a fainted Illusion user no
 * longer stands in the way (deep.py; off in the one-turn search that is already deployed). `truth` (belief.py, evaluation only): {seen, unseen}: the opponent's real
 * sets, for the Pokemon that have been seen, or for the rest of its team; everything is still drawn, so that the dice stay the same.
 * With `items` only the real (original) item and ability of the seen Pokemon are known: the set is drawn among those that have them. A Pokemon that is missing from `truth.seen`
 * is drawn as usual. `truth.why` counts what could not be told.
 * `deduce` (scripts/netv2_deduce): the sets of the seen Pokemon are weighed by what the battle has shown of them.
 * With `moves` (scripts/netv2_moves) only the four real moves of the seen Pokemon are known: the set is drawn among the library's sets with exactly these moves that fit what was shown. */
function resample(battle, t, opp, prng, keepFainted = false, truth = null, kept = null, exact = null, deduce = null) {
  const side = battle.sides[opp];
  const L = E.lib(9);
  const seen = new Set();
  for (const [key, mon] of t.oppTeam) {
    const p = side.pokemon.find(x => x.fullname === key);
    if (!p) return false;  // Illusion or a renamed key: leave this world true
    seen.add(p);
    if (keepFainted && mon.fainted && p.baseAbility === 'illusion') continue;
    if (p.illusion || p.baseAbility === 'illusion') return false;
    const v = E.oppView(t, mon);
    const e = L.species.get(E.setSpecies(9, mon.species));
    if (!e || !e.sets.length) return false;  // no library entry: the draw would keep the true set
    const sets = E.consistentRevealed(e.sets, v.revealed, v.ability, v.item, v.tera);
    let told = truth && truth.seen && truth.seen.get(key);
    if (told && !(v.revealed.every(m => told.moves.includes(m)) && (v.tera === null || v.tera === toID(told.tera)))) {
      truth.why.push('a disguise or a borrowed move: what was shown does not fit the real set');
      if (truth.strict) return false;
      told = null;
    }
    let pool = sets;
    if (told && truth.items) {
      // from the whole library: after Trick the item in view is not the one the set came with
      const has = x => toID(x.item) === toID(told.item) && toID(x.ability) === toID(told.ability);
      const same = E.consistentRevealed(e.sets.filter(has), v.revealed, null, null, v.tera);
      if (same.length) pool = same;
      else truth.why.push(`no library set of ${mon.species} with ${told.item} and ${told.ability}`);
    }
    if (told && truth.moves) {
      const with4 = e.sets.filter(x => x.moves.length === told.moves.length && x.moves.every(m => told.moves.includes(toID(m)))), fit = with4.filter(x => v.tera === null || x.tera === v.tera);
      if (fit.length) { pool = E.consistentRevealed(fit, v.revealed, v.ability, v.item, v.tera); if (!mon.fainted) truth.told.push(told.moves.length - v.revealed.length); }
      else truth.why.push(`no library set of ${mon.species} with its moves${with4.length ? ' and its Tera type' : ''}`);
      told = null;  // nothing else of the real set is used
    }
    const w = deduce && !truth ? deduce.weigh(key, e.sets, pool, v) : null;  // scripts/netv2_deduce: the same one throw of the dice, over other weights
    const drawn = w ? w.sets[draw(prng, w.weights)] : pool[draw(prng, pool.map(x => x.n))], s = told && !truth.items ? told : drawn;
    if (kept) kept.set(key, s);
    rebuildMoves(battle, p, s.moves, new Set(v.revealed));
    const fixed = p.ability === 'neutralizinggas' && p.set.ability === 'neutralizinggas' || /^(Ogerpon-.*Tera|Terapagos-.*)$/.test(p.baseSpecies.name);  // shown, or given by its forme
    if (v.ability === null && p.ability === p.baseAbility && !fixed) {
      p.set.ability = s.ability;
      if (p.ability !== toID(s.ability)) p.abilityState = battle.initEffectState({id: toID(s.ability), target: p});  // the same ability keeps its state (Slow Start's turns)
      p.baseAbility = p.ability = toID(s.ability);
    }
    const shown = p.shown || {};
    delete p.shown;
    if (p.ability === 'supremeoverlord' && shown.fallen) p.abilityState.fallen = shown.fallen;
    if (['protean', 'libero'].includes(p.ability) && shown.turned) p.abilityState[p.ability] = true;
    if (p.volatiles['unburden'] && p.ability !== 'unburden') delete p.volatiles['unburden'];
    if (told && v.ability !== null) p.baseAbility = told.base;  // a copied ability (Trace) ends with the switch: the one in view stays the current one only
    if (v.item === null && p.item && mon.item === 'unknown_item') {
      p.set.item = s.item;
      p.item = toID(s.item);
      p.itemState = battle.initEffectState({id: p.item, target: p});
      if (p.volatiles['choicelock'] && !battle.dex.items.get(p.item).isChoice) delete p.volatiles['choicelock'];
      if (!p.volatiles['choicelock'] && battle.dex.items.get(p.item).isChoice && p.isActive && p.lastMove && p.activeMoveActions > 0) {
        p.volatiles['choicelock'] = battle.initEffectState({id: 'choicelock', target: p, move: shown.chosen || p.lastMove.id});
      }
    }
    if (!p.terastallized && s.tera) {
      p.set.teraType = p.teraType = s.tera.charAt(0).toUpperCase() + s.tera.slice(1);
      if (p.canTerastallize) p.canTerastallize = p.teraType;
    }
    p.set.evs = Object.fromEntries(['hp', 'atk', 'def', 'spa', 'spd', 'spe'].map((k, i) => [k, s.evs[i]]));
    p.set.ivs = Object.fromEntries(['hp', 'atk', 'def', 'spa', 'spd', 'spe'].map((k, i) => [k, s.ivs[i]]));
    restat(battle, p);
    // HP: what the player sees is a percentage, not the exact value behind it
    if (p.hp > 0 && mon.hpFraction !== undefined && mon.hpFraction !== null) {
      p.hp = hpInBucket(mon.hpFraction, p.maxhp, prng);
    }
  }
  for (const st of battle.sides.flatMap(x => Object.values(x.sideConditions))) {  // the importer's screens: five turns, or eight with a Light Clay
    if (!st.shown) continue;
    const setter = side.pokemon.find(x => x.fullname === st.shown.setter);
    st.duration = (st.shown.clay ?? (setter && (setter.item === 'lightclay' || toID(setter.set.item) === 'lightclay')) ? 8 : 5) - st.shown.passed;
    delete st.shown;
  }
  const hidden = side.pokemon.map((p, i) => [p, i]).filter(([p]) => !seen.has(p));
  const taken = new Set([...seen].map(p => p.species.baseSpecies));
  const fresh = [];
  if (exact && hidden.length) {  // the rest of the team by Showdown's own rules; if it cannot take the seen ones, as before
    const sets = [...seen].map(p => ({...p.set, moves: p.set.moves.map(toID), ability: battle.dex.abilities.get(p.set.ability).name}));
    const rest = complete(battle.dex, sets, hidden.length, [0, 1, 2, 3].map(() => Math.floor(prng.random() * 0x10000)));
    if (!rest) exact.failed = true;
    else for (const set of rest) { taken.add(battle.dex.species.get(set.species).baseSpecies); fresh.push(set); }
  }
  for (let tries = 0; fresh.length < hidden.length; tries++) {
    assert(tries < 50, 'could not draw hidden team members');
    const seed = [0, 1, 2, 3].map(() => Math.floor(prng.random() * 0x10000));
    for (const set of Teams.generate(FORMAT, {seed})) {
      const base = battle.dex.species.get(set.species).baseSpecies;
      if (fresh.length < hidden.length && !taken.has(base)) { taken.add(base); fresh.push(set); }
    }
  }
  if (truth && truth.unseen) {
    assert.equal(truth.unseen.length, hidden.length, 'another number of unseen Pokemon');
    fresh.splice(0, fresh.length, ...truth.unseen);
  }
  const spent = side.pokemon.every(p => !p.canTerastallize);  // a side Terastallizes once: not again with a newly drawn Pokemon
  hidden.forEach(([old, i], k) => {
    assert(!old.isActive && old.hp === old.maxhp && !old.status, 'an unseen Pokemon has changed');
    const p = new Pokemon(fresh[k], side);
    if (spent) p.canTerastallize = null;
    p.position = i;
    side.pokemon[i] = p;
    const slot = side.team.indexOf(old.set);  // serialisation finds each Pokemon through side.team
    if (slot >= 0) side.team[slot] = fresh[k];
  });
  return true;
}

/** The real sets of side `opp` for `resample`: of the Pokemon that tracker `t` has seen ('seen'), only their item and ability ('items') or only their moves ('moves'), or of all ('all'). */
function truth(battle, t, opp, know) {
  assert(['seen', 'items', 'moves', 'all'].includes(know));
  const why = [], mons = battle.sides[opp].pokemon, worn = new Set(mons.filter(p => p.illusion).map(p => p.illusion.fullname));
  // a name that was only ever worn by a disguised Illusion user belongs to a Pokemon that has not been seen
  const known = mons.filter(p => t.oppTeam.has(p.fullname) && (p.previouslySwitchedIn > 0 || (why.push('a disguise: its real owner has not been seen'), false))
    && (!worn.has(p.fullname) || (why.push('a disguise is worn now: it is not this Pokemon that stands there'), false)));
  const of = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'];
  return {
    why, told: [], items: know === 'items', moves: know === 'moves',
    seen: new Map(known.map(p => [p.fullname, {moves: p.set.moves.map(toID), ability: p.set.ability, base: p.baseAbility, item: p.set.item,
      tera: p.set.teraType, evs: of.map(k => p.set.evs[k]), ivs: of.map(k => p.set.ivs[k])}])),
    unseen: know === 'all' ? mons.filter(p => !t.oppTeam.has(p.fullname)).map(p => structuredClone(p.set)) : null,
  };
}

const STATS = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'];

/** The team that `resample` has drawn (`taken`: its map of the sets of the seen Pokemon), complete enough to be put into an earlier position of the same battle by `imposed`. */
function particle(battle, opp, taken) {
  return battle.sides[opp].pokemon.map(p => {
    const s = taken.get(p.fullname), {name, species, level, gender, shiny} = p.set;
    if (!s) return {key: p.fullname, set: structuredClone(p.set)};
    return {key: p.fullname, set: {name, species, level, gender, shiny, moves: s.moves.slice(), ability: s.ability, item: s.item, teraType: s.tera ? s.tera.charAt(0).toUpperCase() + s.tera.slice(1) : p.set.teraType,
      evs: Object.fromEntries(STATS.map((k, i) => [k, s.evs[i]])), ivs: Object.fromEntries(STATS.map((k, i) => [k, s.ivs[i]]))}};
  });
}

/** A `particle` as `truth` for the position of tracker `t`; null if a Pokemon seen there is not in it. */
function imposed(t, team) {
  const of = new Map(team.map(x => [x.key, x.set]));
  if (![...t.oppTeam.keys()].every(k => of.has(k))) return null;
  return {why: [], strict: true, items: false, unseen: team.filter(x => !t.oppTeam.has(x.key)).map(x => structuredClone(x.set)),
    seen: new Map([...t.oppTeam.keys()].map(k => [k, of.get(k)]).map(([k, s]) => [k, {moves: s.moves.map(toID), ability: s.ability, base: toID(s.ability), item: s.item, tera: s.teraType,
      evs: STATS.map(x => s.evs[x]), ivs: STATS.map(x => s.ivs[x])}]))};
}

/** The posterior of the encoder (moves, items, abilities, Tera types, stats of each seen Pokemon of tracker `t`) from weighted sets: [[weight, Map(name -> set as in `truth`)], ...]. */
function beliefs(t, teams) {
  const out = new Map();
  for (const [key, mon] of t.oppTeam) {
    const sp = E.setSpecies(9, mon.species), level = E.oppView(t, mon).level, sum = [new Map(), new Map(), new Map(), new Map()], st = [0, 0, 0, 0, 0, 0];
    let total = 0;
    for (const [w, sets] of teams) {
      const s = sets.get(key);
      if (!s) continue;
      total += w;
      const add = (m, k) => m.set(k, (m.get(k) || 0) + w);
      for (const m of s.moves) add(sum[0], toID(m));
      add(sum[1], toID(s.item)); add(sum[2], toID(s.ability)); if (s.tera) add(sum[3], toID(s.tera));
      E.calcStats(t.G, sp, level, s.evs, s.ivs).forEach((x, i) => { st[i] += w * x; });
    }
    if (!total) continue;
    const [pm, pi, pa, pt] = sum.map(m => E.ranked(new Map([...m].map(([k, w]) => [k, w / total]))));
    out.set(mon, {pm, pi, pa, pt, st: st.map(x => x / total)});
  }
  return out;
}

/** Why `resample` refused (asked afterwards, for the record). */
function refusal(battle, t, opp) {
  for (const [key, mon] of t.oppTeam) {
    const p = battle.sides[opp].pokemon.find(x => x.fullname === key);
    if (!p) return 'renamed Pokemon';
    if (!mon.fainted && (p.illusion || p.baseAbility === 'illusion')) return 'living Illusion user seen';
    const e = E.lib(9).species.get(E.setSpecies(9, mon.species));
    if (!e || !e.sets.length) return 'no library sets for ' + mon.species;
  }
  return 'unknown';
}

/** Showdown choice for side `opp` drawn from opponent-action class probabilities, given in `t`'s frame. */
function reply(battle, t, opp, probs, prng) {
  const side = battle.sides[opp];
  const active = side.active[0];
  const keys = [...t.oppTeam.keys()];
  const act = [...t.oppTeam.values()].find(m => m.active) || null;
  const mids = act ? E.oppView(t, act).mids : [];
  const req = active.getMoveRequestData();
  const usable = new Map(req.moves.filter(m => !m.disabled && m.pp !== 0).map(m => [m.id, m]));
  const switchable = req.trapped || req.maybeTrapped ? [] : side.pokemon.map((p, i) => [p, i]).filter(([p]) => !p.fainted && !p.isActive);
  const options = [], weights = [];
  probs.forEach((w, c) => {
    if (!(w > 0)) return;
    if (c < 6) {
      const hit = switchable.find(([p]) => p.fullname === keys[c]);
      if (hit) { options.push(`switch ${hit[1] + 1}`); weights.push(w); }
    } else if (c === 6) {
      const unseen = switchable.filter(([p]) => !keys.includes(p.fullname));
      for (const [, i] of unseen) { options.push(`switch ${i + 1}`); weights.push(w / unseen.length); }
    } else {
      const j = (c - 7) % KM, tera = c >= 7 + KM, id = mids[j];
      const hp = id && id.startsWith('hiddenpower') ? 'hiddenpower' : id;
      if (!hp || !usable.has(hp) || (tera && !req.canTerastallize)) return;
      options.push(`move ${hp}${tera ? ' terastallize' : ''}`);
      weights.push(w);
    }
  });
  if (!options.length) return 'default';
  return options[draw(prng, weights)];
}

function randomSwitch(battle, opp, prng) {
  const side = battle.sides[opp];
  const bench = side.pokemon.map((p, i) => [p, i]).filter(([p]) => !p.fainted && !p.isActive);
  return bench.length ? `switch ${bench[Math.floor(prng.random() * bench.length)][1] + 1}` : 'pass';
}

module.exports = {resample, beliefs, truth, particle, imposed, refusal, reply, randomSwitch, hpInBucket};
