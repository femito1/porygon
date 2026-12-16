'use strict';
// Honest worlds: the opponent's hidden information redrawn from what one side has seen. Research only.
const assert = require('node:assert/strict');
const {Teams, Pokemon, toID} = require('../../fastenv/js/ps');
const E = require('../../fastenv/js/encoder_v2');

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
 * sets, for the Pokemon that have been seen, or for the rest of its team; everything is still drawn, so that the dice stay the same. */
function resample(battle, t, opp, prng, keepFainted = false, truth = null) {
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
    const drawn = sets[draw(prng, sets.map(x => x.n))], s = truth && truth.seen ? truth.seen.get(key) : drawn;
    if (!s) return false;
    rebuildMoves(battle, p, s.moves, new Set(v.revealed));
    if (v.ability === null && p.ability === p.baseAbility) {
      p.set.ability = s.ability;
      p.baseAbility = p.ability = toID(s.ability);
      p.abilityState = battle.initEffectState({id: p.ability, target: p});
    }
    if (v.item === null && p.item && mon.item === 'unknown_item') {
      p.set.item = s.item;
      p.item = toID(s.item);
      p.itemState = battle.initEffectState({id: p.item, target: p});
      if (p.volatiles['choicelock'] && !battle.dex.items.get(p.item).isChoice) delete p.volatiles['choicelock'];
      if (!p.volatiles['choicelock'] && battle.dex.items.get(p.item).isChoice && p.isActive && p.lastMove && p.activeMoveActions > 0) {
        p.volatiles['choicelock'] = battle.initEffectState({id: 'choicelock', target: p, move: p.lastMove.id});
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
  const hidden = side.pokemon.map((p, i) => [p, i]).filter(([p]) => !seen.has(p));
  const taken = new Set([...seen].map(p => p.species.baseSpecies));
  const fresh = [];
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

/** The real sets of side `opp` for `resample`: of the Pokemon that tracker `t` has seen ('seen'), or of all ('all'). */
function truth(battle, t, opp, know) {
  assert(['seen', 'all'].includes(know));
  const mons = battle.sides[opp].pokemon, of = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'];
  return {
    seen: new Map(mons.filter(p => t.oppTeam.has(p.fullname)).map(p => [p.fullname, {moves: p.set.moves.map(toID), ability: p.set.ability, item: p.set.item,
      tera: p.set.teraType, evs: of.map(k => p.set.evs[k]), ivs: of.map(k => p.set.ivs[k])}])),
    unseen: know === 'all' ? mons.filter(p => !t.oppTeam.has(p.fullname)).map(p => structuredClone(p.set)) : null,
  };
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

module.exports = {resample, truth, refusal, reply, randomSwitch, hpInBucket};
