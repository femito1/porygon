'use strict';
// Build a Showdown battle from ONE player's message stream (logs + its requests): its exact team from the request, the
// opponent's seen Pokemon with placeholder sets (worlds.resample redraws every hidden field), and the dynamic state at a
// joint move request, or at the choice of a replacement for our fainted active Pokemon. Hidden counters (sleep, confusion, effect durations not shown) are drawn. Research code.
const assert = require('node:assert/strict');
const {TrackedBattle} = require('../netv2_early_turn/clone');
const {Teams, toID} = require('../../fastenv/js/ps');
const {SideTracker} = require('../../fastenv/js/tracker');
const W = require('./worlds');

const FORMAT = 'gen9randombattle';
const MUTE = {onLog() {}, onRequest() {}, onError() {}, markChosen() {}};
const STATS = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'];
const flat = o => Object.fromEntries(STATS.map(s => [s, o]));

class Unsupported extends Error {}
const no = reason => { throw new Unsupported(reason); };

// Volatiles: tracker effect -> [showdown id, default full duration or null]
const VOL = {
  SUBSTITUTE: ['substitute'], CONFUSION: ['confusion'], LEECH_SEED: ['leechseed'], TAUNT: ['taunt', 3], ENCORE: ['encore', 3],
  YAWN: ['yawn', 2], FOCUS_ENERGY: ['focusenergy'], AQUA_RING: ['aquaring'], INGRAIN: ['ingrain'], MAGNET_RISE: ['magnetrise', 5],
  CURSE: ['curse'], NIGHTMARE: ['nightmare'], SALT_CURE: ['saltcure'], TAR_SHOT: ['tarshot'], GLAIVE_RUSH: ['glaiverush', 2],
  CHARGE: ['charge'], TORMENT: ['torment'], HEAL_BLOCK: ['healblock', 2], EMBARGO: ['embargo', 5], THROAT_CHOP: ['throatchop', 2],
  NO_RETREAT: ['noretreat'], OCTOLOCK: ['octolock'], SYRUP_BOMB: ['syrupbomb', 3], GASTRO_ACID: ['gastroacid'], SMACK_DOWN: ['smackdown'],
  TRAPPED: ['trapped'], MUST_RECHARGE: ['mustrecharge', 2], FLASH_FIRE: ['flashfire'],
  DESTINY_BOND: ['destinybond'], MINIMIZE: ['minimize'], DEFENSE_CURL: ['defensecurl'], LASER_FOCUS: ['laserfocus', 2],
  DISABLE: ['disable', 4], ATTRACT: ['attract'], FORESIGHT: ['foresight'], MIRACLE_EYE: ['miracleeye'], IMPRISON: ['imprison'],
  POWER_TRICK: ['powertrick'], AUTOTOMIZE: ['autotomize'], DRAGON_CHEER: ['dragoncheer'],
};
const TRAPS = new Set(['PARTIALLY_TRAPPED', 'BIND', 'WRAP', 'FIRE_SPIN', 'WHIRLPOOL', 'SAND_TOMB', 'MAGMA_STORM', 'INFESTATION', 'CLAMP',
  'SNAP_TRAP', 'THUNDER_CAGE']);
const TRAP_IDS = new Set([...TRAPS].map(toID));
// informational or ended by the turn boundary
const IGNORE = new Set(['PROTECT', 'ENDURE', 'FLINCH', 'ROOST', 'FOLLOW_ME', 'RAGE_POWDER', 'HELPING_HAND', 'MAGIC_COAT', 'SNATCH',
  'QUASH', 'INSTRUCT', 'FEINT', 'CELEBRATE', 'SPOTLIGHT', 'POWDER', 'ELECTRIFY', 'CRAFTY_SHIELD', 'MAT_BLOCK', 'QUICK_GUARD', 'WIDE_GUARD',
  'KINGS_SHIELD', 'SPIKY_SHIELD', 'BANEFUL_BUNKER', 'SILK_TRAP', 'OBSTRUCT', 'BURNING_BULWARK', 'MAX_GUARD', 'BEAK_BLAST', 'FOCUS_PUNCH',
  'AFTER_YOU', 'DISGUISE', 'ICE_FACE', 'ZERO_TO_HERO', 'BATTLE_BOND', 'POWER_CONSTRUCT', 'COMMANDER', 'TERA_SHIFT', 'TERA_SHELL',
  'FALLEN', 'FALLEN1', 'FALLEN2', 'FALLEN3', 'FALLEN4', 'FALLEN5', 'SUPREME_OVERLORD', 'UNKNOWN', 'GUARD_DOG', 'QUICK_DRAW', 'QUICK_CLAW',
  'CUSTAP_BERRY', 'FOCUS_BAND', 'LEPPA_BERRY', 'CUD_CHEW', 'TIDY_UP', 'STRUGGLE', 'MIMICRY', 'ORICHALCUM_PULSE', 'HADRON_ENGINE',
  'PROTOSYNTHESIS', 'QUARK_DRIVE', 'DANCER', 'TRICK', 'SKILL_SWAP', 'SPITE', 'GRUDGE', 'FICKLE_BEAM', 'POLTERGEIST', 'HEAL_BELL',
  'AROMATHERAPY', 'COURT_CHANGE', 'MAGNITUDE', 'SPARKLING_ARIA', 'EERIE_SPELL', 'THERMAL_EXCHANGE', 'TOXIC_DEBRIS', 'ILLUSION',
  'SCREEN_CLEANER', 'PASTEL_VEIL', 'SYNCHRONIZE', 'INNARDS_OUT', 'AFTERMATH', 'IRON_BARBS', 'ROUGH_SKIN', 'LIQUID_OOZE', 'MUMMY',
  'LINGERING_AROMA', 'WANDERING_SPIRIT', 'TANGLING_HAIR', 'STICKY_HOLD', 'SUCTION_CUPS', 'SYMBIOSIS', 'ANTICIPATION', 'FOREWARN',
  'TELEPATHY', 'OBLIVIOUS', 'OWN_TEMPO', 'IMMUNITY', 'INSOMNIA', 'VITAL_SPIRIT', 'LIMBER', 'WATER_VEIL', 'WATER_BUBBLE', 'FLOWER_VEIL',
  'SWEET_VEIL', 'AROMA_VEIL', 'HEALER', 'HYDRATION', 'SHED_SKIN', 'LIGHTNING_ROD', 'STORM_DRAIN', 'BAD_DREAMS', 'EMERGENCY_EXIT',
  'WIMP_OUT', 'RIPEN', 'SAFETY_GOGGLES', 'PROTECTIVE_PADS', 'PURSUIT', 'GULP_MISSILE', 'BURN_UP', 'POWER_SHIFT', 'POWER_SPLIT',
  'SLOW_START', 'GUARD_SPLIT', 'SPEED_SWAP', 'SKETCH', 'MIMIC', 'LOCK_ON', 'MIND_READER', 'BIDE', 'STICKY_WEB', 'PSYCHIC_TERRAIN',
  'ELECTRIC_TERRAIN', 'MISTY_TERRAIN', 'GRASSY_TERRAIN', 'TYPEADD', 'TYPECHANGE']);

function parseStream(stream, dex) {
  const S = {turn: 0, afterUpkeep: false, uses: new Map(), last: new Map(), since: new Map(), starts: new Map(), weather: null,
    field: new Map(), sides: new Map(), sleep: new Map(), conf: new Map(), moved: new Map(), perish: new Map(),
    active: new Map(), tox: new Map(), slept: new Map(), pressure: new Set(), lastTurn: new Map(), lostItem: new Set(), types: new Map(), setter: new Map(), lastUser: new Map(),
    slots: new Map(), transformed: new Set(),  // slots: 'p1|wish' -> who set it and when
    formes: new Map(), details: new Map(),  // the forme it is in until it leaves the field (Minior-Meteor, Cramorant-Gulping, Morpeko-Hangry), and the one it comes back in (Palafin-Hero, Ogerpon-Teal-Tera)
    gas: new Set(),  // who has shown Neutralizing Gas: the tracker keeps it as a field effect only
    trapper: new Map()};  // trapped Pokemon -> who traps it, until that one leaves the field
  const leaves = w => { for (const [v, by] of [...S.trapper]) if (by === w) S.trapper.delete(v); };
  const who = id => id.slice(0, 2) + ': ' + id.slice(id.indexOf(':') + 2);  // 'p1a: Name' -> 'p1: Name'
  const add = (m, k, v = 1) => m.set(k, (m.get(k) || 0) + v);
  for (const chunk of stream) {
    for (const line of chunk.split('\n')) {
      if (!line.startsWith('|') || line.startsWith('|request|')) continue;
      const e = line.split('|');
      const at = {turn: S.turn, afterUpkeep: S.afterUpkeep};
      switch (e[1]) {
        case 'turn': S.turn = Number(e[2]); S.afterUpkeep = false; break;
        case 'upkeep':
          S.afterUpkeep = true;  // a Wish at full HP and a Future Sight on an empty slot end without a message
          for (const [k, v] of [...S.slots]) if ((k.endsWith('|wish') && S.turn > v.turn) || (k.endsWith('|futuremove') && S.turn > v.turn + 1)) S.slots.delete(k);
          break;
        case 'switch': case 'drag': {
          const w = who(e[2]);
          leaves(S.active.get(w.slice(0, 2))); S.trapper.delete(w);
          S.active.set(w.slice(0, 2), w); S.transformed.delete(w); S.formes.delete(w); S.details.set(w, e[3].split(', ')[0]);
          if (S.tox.has(w)) S.tox.set(w, 0);
          S.since.set(w, at); S.moved.set(w, 0); S.last.delete(w); S.lostItem.delete(w); S.types.delete(w);
          for (const k of [...S.starts.keys()]) if (k.startsWith(w + '|')) S.starts.delete(k);
          S.conf.delete(w);
          break;
        }
        case 'move': {
          const w = who(e[2]), id = toID(e[3]);
          if (!e.slice(4).some(x => x.startsWith('[from]'))) {
            const foe = S.active.get(w.startsWith('p1') ? 'p2' : 'p1');
            const mv = dex.moves.get(id);
            const pressured = foe && S.pressure.has(foe) && mv.exists && mv.target !== 'self' && !['allySide', 'allyTeam'].includes(mv.target);
            S.lastUser.set(w.slice(0, 2), w);
            if (['wish', 'healingwish', 'lunardance'].includes(id) && !S.slots.has(w.slice(0, 2) + '|' + id)) S.slots.set(w.slice(0, 2) + '|' + id, {by: w, ...at});
            add(S.uses, w + '|' + id, pressured ? 2 : 1); S.last.set(w, id); add(S.moved, w); S.lastTurn.set(w, S.turn);
            if (id === 'sleeptalk' && S.sleep.has(w) && S.slept.get(w) !== S.turn) { S.sleep.get(w).attempts++; S.slept.set(w, S.turn); }
          }
          break;
        }
        case 'cant': {
          const w = who(e[2]);
          if (e[3] === 'slp' && S.sleep.has(w) && S.slept.get(w) !== S.turn) { S.sleep.get(w).attempts++; S.slept.set(w, S.turn); }
          break;
        }
        case '-fail': {
          const w = who(e[2]), id = S.last.get(w), slot = w.slice(0, 2) + '|' + id;
          if (S.slots.has(slot) && S.slots.get(slot).by === w && S.slots.get(slot).turn === S.turn) S.slots.delete(slot);
          break;
        }
        case '-heal': {
          const from = e.find(x => x.startsWith('[from] move: '));
          if (from) S.slots.delete(e[2].slice(0, 2) + '|' + toID(from.slice(13)));
          break;
        }
        case 'faint': leaves(who(e[2])); break;
        case '-transform': S.transformed.add(who(e[2])); break;
        case '-formechange': S.formes.set(who(e[2]), e[3].split(', ')[0]); break;
        case 'detailschange': S.formes.delete(who(e[2])); S.details.set(who(e[2]), e[3].split(', ')[0]); break;
        case '-terastallize': if (S.formes.get(who(e[2])) === 'Morpeko-Hangry') S.details.set(who(e[2]), 'Morpeko-Hangry'); break;  // it stays hungry, without a message
        case '-ability': if (e[3] === 'Neutralizing Gas') S.gas.add(who(e[2])); break;
        case '-damage':
          if (e.includes('[from] psn') && S.tox.has(who(e[2]))) S.tox.set(who(e[2]), S.tox.get(who(e[2])) + 1);
          break;
        case '-status':
          if (e[3] === 'tox') S.tox.set(who(e[2]), 0); else S.tox.delete(who(e[2]));
          if (e[3] === 'slp') S.sleep.set(who(e[2]), {attempts: 0, rest: e.slice(4).some(x => x === '[from] move: Rest'), ...at});
          break;
        case '-curestatus': S.tox.delete(who(e[2])); if (e[3] === 'slp') S.sleep.delete(who(e[2])); break;
        case '-start': {
          const w = who(e[2]), eff = toID(e[3].replace(/^(move|ability|item): /, ''));
          S.starts.set(w + '|' + eff, at);
          if (eff === 'futuresight' || eff === 'doomdesire') S.slots.set((w.startsWith('p1') ? 'p2' : 'p1') + '|futuremove', {by: w, move: eff, ...at});
          if (eff === 'confusion') S.conf.set(w, 0);
          if (eff === 'typechange' && e[4]) S.types.set(w, e[4]);
          if (eff.startsWith('perish')) S.perish.set(w, Number(eff.slice(6)));
          break;
        }
        case '-activate': {
          const w = who(e[2]);
          if (toID(e[3]) === 'confusion' && S.conf.has(w)) S.conf.set(w, S.conf.get(w) + 1);
          if (toID(e[3]) === 'trapped' || TRAP_IDS.has(toID(e[3].replace('move: ', '')))) S.trapper.set(w, S.active.get(w.startsWith('p1') ? 'p2' : 'p1'));
          if (TRAP_IDS.has(toID(e[3].replace('move: ', '')))) S.starts.set(w + '|' + toID(e[3].replace('move: ', '')), at);
          break;
        }
        case '-end': {
          const w = who(e[2]), eff = toID((e[3] || '').replace(/^(move|ability|item): /, ''));
          S.starts.delete(w + '|' + eff);
          if (eff === 'confusion') S.conf.delete(w);
          if (eff === 'futuresight' || eff === 'doomdesire') S.slots.delete(w.slice(0, 2) + '|futuremove');
          break;
        }
        case '-enditem': S.lostItem.add(who(e[2])); break;
        case '-ability':
          if (toID(e[3]) === 'pressure') S.pressure.add(who(e[2]));
          break;
        case '-weather':
          if (e[2] === 'none') S.weather = null;
          else if (!e.includes('[upkeep]')) S.weather = {id: toID(e[2]), from: e.find(x => x.startsWith('[from]')) || null, of: e.find(x => x.startsWith('[of]')) || null, ...at};
          break;
        case '-fieldstart':
          if (toID(e[2]).endsWith('terrain')) for (const k of [...S.field.keys()]) if (k.endsWith('terrain')) S.field.delete(k);
          S.field.set(toID(e[2].replace(/^move: /, '')), {from: e.find(x => x.startsWith('[of]')) || null, ...at}); break;
        case '-fieldend': S.field.delete(toID(e[2].replace(/^move: /, ''))); break;
        case '-sidestart': {
          const k = e[2].slice(0, 2) + '|' + toID(e[3].replace(/^move: /, ''));
          S.sides.set(k, at); S.setter.set(k, S.lastUser.get(e[2].slice(0, 2)));
          break;
        }
        case '-sideend': S.sides.delete(e[2].slice(0, 2) + '|' + toID(e[3].replace(/^move: /, ''))); break;
        case '-swapsideconditions': {
          const out = new Map();
          for (const [k, v] of S.sides) out.set((k.startsWith('p1') ? 'p2' : 'p1') + k.slice(2), v);
          S.sides = out;
          break;
        }
        default:
      }
    }
  }
  return S;
}

// residuals since an effect started, seen from the start of turn `turn`
const elapsed = (at, turn) => Math.max(0, at.turn === 0 ? turn - 1 : turn - at.turn - (at.afterUpkeep ? 1 : 0));

function speciesName(battle, id) { return battle.dex.species.get(id).name; }

/** The species a Pokemon had at the start of the battle: Palafin for Palafin-Hero, Ogerpon-Wellspring for Ogerpon-Wellspring-Tera. */
function original(dex, name) { const sp = dex.species.get(name); return sp.battleOnly ? dex.species.get(sp.battleOnly) : sp; }

function spreadFor(dex, set, r, forme) {
  const sp = dex.species.get(forme || set.species);  // a request shows the stats of the forme it is in
  const max = Number(r.condition.split(' ')[0].split('/')[1]);
  const want = r.stats;
  for (const [atkEv, atk] of [[85, 31], [0, 0]]) for (const [speEv, spe] of [[85, 31], [0, 0]]) for (let hp = 85; hp >= 0; hp -= 4) {
    const evs = {...flat(85), hp, atk: atkEv, spe: speEv}, ivs = {...flat(31), atk, spe};
    const st = {};
    for (const k of STATS) {
      const b = sp.baseStats[k];
      st[k] = k === 'hp' ? Math.floor((2 * b + ivs[k] + Math.floor(evs[k] / 4)) * set.level / 100) + set.level + 10
        : Math.floor((2 * b + ivs[k] + Math.floor(evs[k] / 4)) * set.level / 100) + 5;
    }
    if (STATS.slice(1).every(k => st[k] === want[k]) && (!max || r.condition.endsWith('fnt') || st.hp === max || sp.maxHP)) return {evs, ivs};
  }
  return null;
}

function ownSets(req, dex, S = null) {
  return req.side.pokemon.map(r => {
    const d = r.details.split(', ');
    const level = Number((d.find(x => /^L\d+$/.test(x)) || 'L100').slice(1));
    const gender = d.find(x => x === 'M' || x === 'F') || '';
    return {name: r.ident.slice(r.ident.indexOf(':') + 2), species: original(dex, d[0]).name, level, gender, moves: r.moves.slice(),
      ability: r.baseAbility, item: r.item, teraType: r.teraType, evs: flat(84), ivs: flat(31)};
  }).map((set, i) => Object.assign(set, spreadFor(dex, set, req.side.pokemon[i], (S && S.formes.get(req.side.pokemon[i].ident.slice(0, 2) + ': ' + set.name)) || req.side.pokemon[i].details.split(', ')[0]) || {}));
}

function oppSets(battle, t, prng, S) {
  const sets = [];
  const order = [...t.oppTeam.entries()].sort((a, b) => Number(b[1].active) - Number(a[1].active));
  for (const [key, m] of order) {
    const sp = original(battle.dex, S.details.get(key) || m.species);
    if (!sp.exists) no('opponent species');
    const moves = [...m.movesMap().keys()].filter(x => x !== 'struggle' && battle.dex.moves.get(x).exists);
    sets.push({name: key.slice(4), species: sp.name, level: m.level || 80, gender: m.gender || '', moves: moves.length ? moves : ['splash'],
      ability: m.abilityP || (S.gas.has(key) ? 'neutralizinggas' : '') || toID(m.possibleAbilities[0] || sp.abilities[0]), item: m.item === 'unknown_item' ? 'leftovers' : (m.item || ''),
      teraType: m.teraType ? m.teraType.charAt(0) + m.teraType.slice(1).toLowerCase() : sp.types[0], evs: flat(84), ivs: flat(31)});
  }
  const taken = new Set(sets.map(s => battle.dex.species.get(s.species).baseSpecies));
  for (let n = 0; sets.length < 6; n++) {
    assert(n < 20, 'placeholders');
    for (const s of Teams.generate(FORMAT, {seed: [n, 7, 7, Math.floor(prng.random() * 65536)]})) {
      const b = battle.dex.species.get(s.species).baseSpecies;
      if (sets.length < 6 && !taken.has(b)) { taken.add(b); sets.push(s); }
    }
  }
  return sets;
}

/** Put a Pokemon in the formes the log last gave it. The team was built from the species it started with, and starting the battle may have changed the active one. */
function setForme(battle, p, S, w) {
  if (S.details.has(w)) {  // the forme it keeps on the bench
    const base = battle.dex.species.get(S.details.get(w));
    p.baseSpecies = base;
    // a Terastal forme, and a Morpeko that was hungry when it Terastallized, go back to the first species on fainting
    p.formeRegression = !p.fainted && (/-(Tera|Stellar)$/.test(base.name) || base.name === 'Morpeko-Hangry');
    const now = p.species;  // the public description names the forme it keeps, not the one of the moment
    p.species = base; p.details = p.getUpdatedDetails(); p.species = now;
    if (!S.transformed.has(w) || !p.isActive) {
      if (p.species.name !== base.name) p.setSpecies(base);
      p.updateMaxHp();
    }
    if (/^(Ogerpon-.*Tera|Terapagos-.*)$/.test(base.name)) {
      p.baseAbility = p.ability = toID(base.abilities['0']);
      p.abilityState = battle.initEffectState({id: p.ability, target: p});
    }
  }
  const forme = battle.dex.species.get(S.formes.get(w) || p.baseSpecies.name);
  if (p.isActive && !p.fainted && !S.transformed.has(w) && p.species.name !== forme.name) p.setSpecies(forme);
}

function setStatus(battle, p, status, S, w, prng) {
  if (!status) return;
  p.status = status;
  p.statusState = battle.initEffectState({id: status, target: p});
  if (status === 'slp') {
    const s = S.sleep.get(w) || {attempts: 0, rest: false};
    if (s.rest) p.statusState.source = p;  // Sleep Clause does not count it
    const start = s.rest ? 3 : [2, 3, 4].filter(x => x > s.attempts)[Math.floor(prng.random() * [2, 3, 4].filter(x => x > s.attempts).length)] || s.attempts + 1;
    p.statusState.startTime = start;
    p.statusState.time = Math.max(1, start - s.attempts);
  }
}

function hydrate(battle, p, m, S, w, side, turn, prng, own) {
  // m: tracker Mon (our own or the opponent's), w: 'pN: Name'
  p.boosts = Object.fromEntries(Object.keys(p.boosts).map(k => [k, m.boosts[k] || 0]));
  if (!own) {
    if (m.fainted) p.hp = 0;
    else p.hp = W.hpInBucket(m.hpFraction, p.maxhp, prng);
  }
  if (m.item === null || m.item === '') { p.item = ''; p.itemState = battle.initEffectState({id: '', target: p}); }
  setStatus(battle, p, m.fainted ? '' : (m.status || '').toLowerCase(), S, w, prng);
  if (m.status === 'TOX') p.statusState.stage = S.tox.has(w) ? S.tox.get(w) : Math.max(0, m.statusCounter);
  for (const mv of p.moveSlots) {
    const used = S.uses.get(w + '|' + mv.id) || 0;
    if (!own) mv.pp = Math.max(0, mv.maxpp - used);
  }
  if (m.tera && m.teraType) p.terastallized = m.teraType.charAt(0) + m.teraType.slice(1).toLowerCase();
  if (!p.isActive) return;
  p.volatiles = {};
  const since = S.since.get(w) || {turn: 0, afterUpkeep: false};
  p.activeTurns = Math.max(0, turn - since.turn);
  p.activeMoveActions = S.moved.get(w) || 0;
  const last = S.last.get(w);
  if (last) { p.lastMove = battle.dex.getActiveMove(last); p.lastMoveUsed = p.lastMove; }
  for (const [eff, count] of m.effects) {
    if (IGNORE.has(eff) || (S.full && (eff === 'FUTURE_SIGHT' || eff === 'DOOM_DESIRE'))) continue;  // a slot condition: pendingSlots
    if (eff.startsWith('PERISH')) {
      p.addVolatile('perishsong');
      p.volatiles['perishsong'].duration = Number(eff.slice(6)) || 1;
      continue;
    }
    if (/^(PROTOSYNTHESIS|QUARKDRIVE)(ATK|DEF|SPA|SPD|SPE)$/.test(eff)) {
      const id = eff.startsWith('PROTO') ? 'protosynthesis' : 'quarkdrive';
      p.volatiles[id] = battle.initEffectState({id, target: p, bestStat: eff.slice(-3).toLowerCase()});
      continue;
    }
    if (/^STOCKPILE\d$/.test(eff) || eff === 'STOCKPILE') {
      p.volatiles['stockpile'] = battle.initEffectState({id: 'stockpile', target: p, layers: Number(eff.slice(9)) || count || 1});
      continue;
    }
    const foe = side.foe.active[0];
    if ((TRAPS.has(eff) || eff === 'TRAPPED') && !S.trapper.has(w)) continue;  // who trapped it has left: the trap is over
    if (TRAPS.has(eff)) {
      const passed = elapsed(S.starts.get(w + '|' + toID(eff)) || since, turn), left = [5, 6].filter(x => x > passed);  // it lasts 5 or 6 turns
      p.volatiles['partiallytrapped'] = battle.initEffectState({id: 'partiallytrapped', target: p, source: foe, sourceSlot: foe.getSlot(),
        sourceEffect: battle.dex.moves.get(eff === 'PARTIALLY_TRAPPED' ? 'wrap' : eff.toLowerCase().replace('_', '')),
        duration: left.length ? left[Math.floor(prng.random() * left.length)] - passed : 1, boundDivisor: foe.item === 'bindingband' ? 6 : 8});  // without it the trap does no damage
      continue;
    }
    const v = VOL[eff];
    if (!v) no('volatile ' + eff);
    const [id, full] = v;
    const st = p.volatiles[id] = battle.initEffectState({id, name: battle.dex.conditions.get(id).name, target: p, source: foe, sourceSlot: foe.getSlot()});
    const at = S.starts.get(w + '|' + id) || S.starts.get(w + '|' + toID(eff)) || since;
    if (full) st.duration = Math.max(1, full - elapsed(at, turn));
    if (id === 'noretreat') p.volatiles['trapped'] = battle.initEffectState({id: 'trapped', name: 'trapped', target: p, source: p, sourceSlot: p.getSlot()});
    if (id === 'substitute') st.hp = Math.floor(p.maxhp / 4);
    if (id === 'confusion') {
      const tries = S.conf.get(w) || 0;
      const opts = [2, 3, 4, 5].filter(x => x > tries);
      st.time = (opts.length ? opts[Math.floor(prng.random() * opts.length)] : tries + 1) - tries;
    }
    if (id === 'encore' || id === 'disable') {
      if (!last) no(id + ' without a last move');
      st.move = last;
    }
    if (id === 'leechseed' || id === 'attract' || id === 'trapped') { st.source = foe; st.sourceSlot = foe.getSlot(); }
  }
  if (S.types.has(w)) { const ty = S.types.get(w).split('/'); p.setType(ty); p.apparentType = ty.join('/'); }
  // Slow Start counts down in the ability's state at the end of each turn, but not of the one it came in; it starts anew when Neutralizing Gas leaves
  if (p.ability === 'slowstart') {
    const at = S.starts.get(w + '|slowstart');
    p.abilityState.counter = at ? Math.max(0, 5 - (turn - at.turn) + (at.afterUpkeep || at.turn === since.turn ? 1 : 0)) : 0;
  }
  if (last && p.item && battle.dex.items.get(p.item).isChoice && p.activeMoveActions > 0) {
    p.volatiles['choicelock'] = battle.initEffectState({id: 'choicelock', target: p, move: last});
  }
  const lastData = last && battle.dex.moves.get(last);
  if (lastData && lastData.stallingMove && S.lastTurn.get(w) === turn - 1) {
    p.volatiles['stall'] = battle.initEffectState({id: 'stall', target: p, counter: 3, duration: 1});
  }
  for (const k of S.starts.keys()) {  // volatiles the tracker does not keep (ability starts such as Flash Fire)
    if (!k.startsWith(w + '|')) continue;
    const id = k.slice(w.length + 1);
    if (id === 'flashfire' && !p.volatiles[id]) p.volatiles[id] = battle.initEffectState({id, target: p});
  }
  if (p.ability === 'unburden' && !p.item && S.lostItem.has(w)) p.volatiles['unburden'] = battle.initEffectState({id: 'unburden', target: p});
}

function fieldDuration(full, at, turn, S, extender) { return Math.max(1, (extender ? 8 : full) - elapsed(at, turn)); }

function startOfTurn(battle) {
  for (const side of battle.sides) {
    for (const pokemon of side.active) {
      if (!pokemon || pokemon.fainted) continue;
      pokemon.maybeDisabled = false;
      pokemon.maybeLocked = false;
      for (const slot of pokemon.moveSlots) { slot.disabled = false; slot.disabledSource = ''; }
      battle.runEvent('DisableMove', pokemon);
      for (const slot of pokemon.moveSlots) {
        const move = battle.dex.getActiveMove(slot.id);
        battle.singleEvent('DisableMove', move, null, pokemon);
        if (move.flags['cantusetwice'] && pokemon.lastMove?.id === slot.id) pokemon.disableMove(pokemon.lastMove.id);
      }
      pokemon.trapped = pokemon.maybeTrapped = false;
      battle.runEvent('TrapPokemon', pokemon);
      if (!pokemon.knownType || battle.dex.getImmunity('trapped', pokemon)) battle.runEvent('MaybeTrapPokemon', pokemon);
      for (const source of pokemon.foes()) {
        const species = (source.illusion || source).species;
        if (!species.abilities) continue;
        for (const slot in species.abilities) {
          const name = species.abilities[slot];
          if (name === source.ability) continue;
          const ability = battle.dex.abilities.get(name);
          if (battle.ruleTable.has('-ability:' + ability.id)) continue;
          if (pokemon.knownType && !battle.dex.getImmunity('trapped', pokemon)) continue;
          battle.singleEvent('FoeMaybeTrapPokemon', ability, {}, pokemon, source);
        }
      }
    }
  }
}

/** Wish, Healing Wish, Lunar Dance and Future Sight still to come at the start of turn `turn`. */
function pendingSlots(battle, S, turn) {
  for (const [k, {by, turn: used, move}] of S.slots) {
    const [pid, id] = k.split('|');
    const side = battle.sides[pid === 'p1' ? 0 : 1], source = battle.sides[by.startsWith('p1') ? 0 : 1].pokemon.find(x => x.fullname === by);
    if (!source) no('who set ' + id);
    if ((id === 'wish' && turn > used + 1) || (id === 'futuremove' && turn > used + 2)) continue;  // over, with nobody there to show it
    if ((id === 'healingwish' || id === 'lunardance') && !source.fainted) continue;  // it failed
    const st = side.slotConditions[0][id] = battle.initEffectState({id, target: side, source, sourceSlot: source.side.id + 'a', isSlotCondition: true});  // the slot it was used from: by now the user may sit on the bench
    if (id === 'wish') Object.assign(st, {hp: source.maxhp / 2, startingTurn: used - 1});
    if (id === 'futuremove') {
      const mv = battle.dex.moves.get(move);
      Object.assign(st, {targetSlot: side.active[0].getSlot(), endingTurn: used + 1, move, moveData: {id: move, name: mv.name, accuracy: 100,
        basePower: mv.basePower, category: 'Special', priority: 0, flags: {...mv.flags}, ...(move === 'futuresight' && {ignoreImmunity: false}), effectType: 'Move', type: mv.type}});
    }
  }
}

/** A TrackedBattle-like object whose battle is rebuilt from player `focal`'s stream. Throws Unsupported. `full` (deep.py): also delayed
 * effects, and a transformed active Pokemon is refused; off in the one-turn search that is already deployed. */
function importRun(stream, focal, seed, prng, username = null, full = false) {
  const t = new SideTracker({format: FORMAT, side: focal, username});
  for (const message of stream) t.onLog(message);
  const req = t.lastRequest;
  const faint = !!(req && req.forceSwitch && req.forceSwitch[0]);  // replacements come after the turn's residual effects (gen 5 on)
  if (!req || req.wait || (!req.active && !faint)) no('not a move request');
  if (faint && (!req.side.pokemon[0].condition.endsWith(' fnt') || req.side.pokemon.some(r => r.reviving))) no('a switch in mid-turn');
  const turn = t.turn + (faint ? 1 : 0);  // the coming turn: every duration is counted from its start
  const probe = new TrackedBattle(FORMAT, seed, [[], []], false);
  const battle0 = probe.sim.battle;
  const S = parseStream(stream, battle0.dex);
  S.full = full;
  const mine = ownSets(req, battle0.dex, S);
  const theirs = oppSets(battle0, t, prng, S);
  const teams = focal === 0 ? [mine, theirs] : [theirs, mine];
  const run = new TrackedBattle(FORMAT, seed, teams, false);
  run.trackers = [MUTE, MUTE];
  run.sim.start();
  const battle = run.sim.battle;
  const opp = 1 - focal;
  if (battle.sides[focal].active[0].name !== mine[0].name) no('own active order');
  // own side: exact stats, HP, PP, tera from the request
  const own = battle.sides[focal];
  req.side.pokemon.forEach((r, i) => {
    const p = own.pokemon[i];
    const [hp, st] = r.condition.split(' ');
    const [cur, max] = hp.split('/').map(Number);
    setForme(battle, p, S, r.ident.slice(0, 2) + ': ' + p.name);
    if (!p.transformed) {
      p.maxhp = p.baseMaxhp = max || p.maxhp;
      const stats = {hp: p.maxhp, ...r.stats};
      p.baseStoredStats = stats;
      for (const k of STATS.slice(1)) p.storedStats[k] = stats[k];
      p.speed = p.storedStats.spe;
    }
    p.hp = st === 'fnt' ? 0 : cur;
    if (st === 'fnt') { p.fainted = true; p.status = ''; }
    if (r.terastallized) p.terastallized = r.terastallized;
    if (r.ability && toID(r.ability) !== p.baseAbility) { p.ability = toID(r.ability); p.abilityState = battle.initEffectState({id: p.ability, target: p}); }
    if (toID(r.item) !== p.item) { p.item = toID(r.item); p.itemState = battle.initEffectState({id: p.item, target: p}); }
    const key = r.ident.slice(0, 2) + ': ' + r.ident.slice(r.ident.indexOf(':') + 2);
    const m = t.team.get(key);
    if (!m) no('own tracker key');
    hydrate(battle, p, {...m, item: p.item, status: st && st !== 'fnt' ? st.toUpperCase() : null, fainted: st === 'fnt',
      hpFraction: m.hpFraction, boosts: m.boosts, effects: m.effects, statusCounter: m.statusCounter, tera: false, teraType: null,
      movesMap: () => m.movesMap()}, S, key, own, turn, prng, true);
    if (i === 0 && !faint) {
      const ms = req.active[0].moves;
      if (ms.length === 1 && ms[0].pp === undefined && ms[0].id !== 'struggle') no('locked move');
      for (const slot of p.moveSlots) slot.pp = Math.max(0, slot.maxpp - (S.uses.get(key + '|' + slot.id) || 0));
      for (const mv of ms) {
        const slot = p.moveSlots.find(x => x.id === toID(mv.id));
        if (slot && typeof mv.pp === 'number') { slot.pp = mv.pp; slot.maxpp = mv.maxpp; }
      }
    } else {
      for (const slot of p.moveSlots) slot.pp = Math.max(0, slot.maxpp - (S.uses.get(key + '|' + slot.id) || 0));
    }
  });
  if (faint ? t.usedTera : req.side.pokemon.some(r => r.terastallized) || !req.active[0].canTerastallize) for (const p of own.pokemon) p.canTerastallize = null;
  // opponent: public state on the placeholders; worlds.resample redraws the hidden fields afterwards
  const side = battle.sides[opp];
  for (const [key, m] of t.oppTeam) {
    const p = side.pokemon.find(x => x.fullname === key);
    if (!p) no('opponent name');
    if (m.fainted) { p.hp = 0; p.fainted = true; p.status = ''; }
    setForme(battle, p, S, key);
    hydrate(battle, p, m, S, key, side, turn, prng, false);
  }
  if (t.oppUsedTera) for (const p of side.pokemon) p.canTerastallize = null;
  for (const s of battle.sides) {
    s.pokemonLeft = s.pokemon.filter(p => !p.fainted).length;
    s.totalFainted = 6 - s.pokemonLeft;
    s.sideConditions = {};
  }
  for (const [k, at] of S.sides) {
    const [pid, id] = k.split('|');
    const s = battle.sides[pid === 'p1' ? 0 : 1];
    const st = s.sideConditions[id] = battle.initEffectState({id, target: s});
    const conds = pid === ['p1', 'p2'][focal] ? t.sideConds : t.oppSideConds;
    const layers = [...conds.entries()].find(([n]) => toID(n) === id);
    if (id === 'spikes' || id === 'toxicspikes') st.layers = layers ? layers[1] : 1;
    const full = {reflect: 5, lightscreen: 5, auroraveil: 5, tailwind: 4, safeguard: 5, mist: 5, luckychant: 5}[id];
    if (full) {
      const who = S.setter.get(k);
      const setter = who && s.pokemon.find(x => x.fullname === who);
      st.duration = fieldDuration(full, at, turn, S, id !== 'tailwind' && !!setter && setter.item === 'lightclay');
    }
  }
  const field = battle.field;
  field.weather = ''; field.weatherState = battle.initEffectState({id: ''});
  field.terrain = ''; field.terrainState = battle.initEffectState({id: ''});
  for (const k of Object.keys(field.pseudoWeather)) if (battle.dex.conditions.get(k).effectType !== 'Format' && !k.endsWith('clausemod')) delete field.pseudoWeather[k];
  if (S.weather) {
    const ext = {sunnyday: 'heatrock', raindance: 'damprock', sandstorm: 'smoothrock', snowscape: 'icyrock', snow: 'icyrock'}[S.weather.id];
    const id = S.weather.id === 'snow' ? 'snowscape' : S.weather.id;
    const cond = battle.dex.conditions.get(id);
    if (!cond.exists) no('weather ' + id);
    field.weather = id;
    field.weatherState = battle.initEffectState({id, duration: cond.duration ? fieldDuration(5, S.weather, turn, S, false) : 0});
    if (field.weatherState.duration && elapsed(S.weather, turn) >= 5) field.weatherState.duration = fieldDuration(8, S.weather, turn, S, true);
    void ext;
  }
  for (const [id, at] of S.field) {
    const cond = battle.dex.conditions.get(id);
    if (!cond.exists) no('field ' + id);
    if (id.endsWith('terrain')) {
      field.terrain = id;
      let d = fieldDuration(5, at, turn, S, false);
      if (elapsed(at, turn) >= 5) d = fieldDuration(8, at, turn, S, true);
      field.terrainState = battle.initEffectState({id, duration: d});
    } else {
      field.pseudoWeather[id] = battle.initEffectState({id, duration: fieldDuration(5, at, turn, S, false)});
    }
  }
  battle.turn = t.turn;
  if (full) {
    for (const s of battle.sides) if (s.active[0].hp > 0 && S.transformed.has(s.active[0].fullname)) no('transformed active');
    pendingSlots(battle, S, turn);
  }
  if (faint) {  // as at the end of Battle.runAction: the turn ends once the replacements are in
    if (!S.afterUpkeep) no('a faint before the end of the turn');
    battle.queue.clear();
    battle.midTurn = true;
    for (const s of battle.sides) {
      const p = s.active[0];
      if (p.hp > 0) p.activeTurns = Math.max(0, p.activeTurns - 1);
      else {  // as in Battle.faintMessages and checkFainted
        p.clearVolatile(false);
        p.isActive = p.isStarted = false;
        s.faintedThisTurn = p;
        if (s.pokemonLeft) { p.status = 'fnt'; p.switchFlag = true; }
      }
    }
    battle.makeRequest('switch');
  } else {
    startOfTurn(battle);
    battle.makeRequest('move');
  }
  // the player already holds its real request; nothing built here is delivered to it
  battle.sentLogPos = battle.log.length;
  battle.sentRequests = true;
  run.trackers[focal] = t;
  run.streams[focal] = stream.slice();
  return run;
}

module.exports = {importRun, parseStream, Unsupported, startOfTurn, ownSets};
