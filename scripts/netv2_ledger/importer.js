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
  CURSE: ['curse'], NIGHTMARE: ['nightmare'], SALT_CURE: ['saltcure'], TAR_SHOT: ['tarshot'], GLAIVE_RUSH: ['glaiverush'],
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
    active: new Map(), tox: new Map(), slept: new Map(), pressure: new Set(), lostItem: new Set(), types: new Map(), setter: new Map(), held: new Map(), clayThen: new Map(), lastUser: new Map(),
    slots: new Map(), transformed: new Set(),  // slots: 'p1|wish' -> who set it and when
    formes: new Map(), details: new Map(),  // the forme it is in until it leaves the field (Minior-Meteor, Cramorant-Gulping, Morpeko-Hangry), and the one it comes back in (Palafin-Hero, Ogerpon-Teal-Tera)
    gas: new Set(),  // who has shown Neutralizing Gas: the tracker keeps it as a field effect only
    attacked: new Map(),  // hits taken in the whole battle (Rage Fist)
    result: new Map(),  // the last move: {turn, ok: true, false (failed, for Stomping Tantrum) or null (neither)}
    stall: new Map(),  // the last Protect that worked: {turn, counter}
    gained: new Set(),  // got an item and has not moved since: a Choice item does not lock it yet
    fainted: new Set(), tera: new Map(), eaten: new Set(), lastItem: new Map(), chipped: new Set(),  // chipped: its substitute has been hit
    acted: new Map(),  // the turn of its last action
    clay: new Set(),  // lost or swapped a Light Clay
    recharge: new Map(),  // the turn of a Giga Impact: it has to recharge at its next action
    bond: new Set(),  // Destiny Bond holds until its next action
    target: new Map(),  // 'pN: Name|encore' or '|disable': the move concerned
    sub: new Map(),  // who made the substitute it stands behind (Shed Tail)
    paid: [],  // PP taken by the Pressure of the foe on the field: [key, foe]
    faints: {p1: 0, p2: 0},
    chosen: new Map(),  // the last move but Struggle: what a Choice item locks
    before: new Map(),  // PP used and hits taken when it came in (Illusion)
    dozing: null,  // has just been said to sleep
    locked: new Map(),  // Outrage and the like: {move, n: turns so far, turn}
    charging: new Map(),  // Meteor Beam and the like without a Power Herb: {move, turn}
    truant: new Set(),  // Truant: loafs at its next action
    trapper: new Map()};  // trapped Pokemon -> who traps it, until that one leaves the field
  const leaves = w => { for (const [v, by] of [...S.trapper]) if (by === w) S.trapper.delete(v); };
  const who = id => id.slice(0, 2) + ': ' + id.slice(id.indexOf(':') + 2);  // 'p1a: Name' -> 'p1: Name'
  const add = (m, k, v = 1) => m.set(k, (m.get(k) || 0) + v);
  let act = null;  // the attack being carried out: {by, mv, target, hits, last: did the last hit reach the Pokemon itself, seen: a message that decides the result}
  const settle = () => {  // as at the end of hitStepMoveHitLoop and useMove
    if (!act) return;
    const {by, mv, target, hits, last, seen, locked, charging} = act;
    if (by && mv.self && mv.self.volatileStatus === 'lockedmove') {
      const now = S.locked.get(by);
      if (hits && !act.over) S.locked.set(by, {move: mv.id, turn: S.turn, n: locked && now ? now.n + 1 : 1}); else S.locked.delete(by);
    }
    if (charging) S.charging.set(by, {move: mv.id, turn: S.turn});
    if (last) add(S.attacked, target, mv.multihit || act.counted ? hits : 1);  // Beat Up gets its number of hits only when used
    if (by) S.result.set(by, {turn: S.turn, ok: seen !== undefined ? seen : hits ? true : mv.category === 'Status' || mv.flags.futuremove ? true : false});
    act = null;
  };
  for (const chunk of stream) {
    for (const line of chunk.split('\n')) {
      if (!line.startsWith('|') || line.startsWith('|request|')) continue;
      const e = line.split('|');
      const at = {turn: S.turn, afterUpkeep: S.afterUpkeep};
      if (e[1] !== 'move' && ['cant', 'switch', 'drag', 'upkeep', 'turn'].includes(e[1])) S.dozing = null;
      if (['move', 'cant', 'switch', 'drag', 'upkeep', 'turn'].includes(e[1])) {
        if (act && act.by && e.some(x => /^\[from\] ?ability: Magic Bounce/.test(x))) act.seen = false;
        settle();
      }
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
          S.conf.delete(w); S.before.set(w, new Map([...S.uses, ['hits', S.attacked.get(w) || 0]])); S.paid = S.paid.filter(x => x[1] !== w);
          const out = S.leaving && S.leaving.side === w.slice(0, 2) ? S.leaving : null; S.leaving = null;
          S.sub.delete(w);
          if (out && e.some(x => /^\[from\] ?Shed Tail/.test(x))) { S.starts.set(w + '|substitute', at); S.sub.set(w, out.by); }
          for (const m of [S.recharge, S.bond, S.chosen, S.result, S.stall, S.gained, S.acted, S.locked, S.charging, S.truant, S.chipped]) m.delete(w);
          break;
        }
        case 'move': {
          const w = who(e[2]), id = toID(e[3]), from = (e.slice(4).find(x => x.startsWith('[from]')) || '').slice(6).trim();
          const foe = S.active.get(w.startsWith('p1') ? 'p2' : 'p1');
          const mv = dex.moves.get(id);
          S.recharge.delete(w); S.bond.delete(w);
          if (id === 'shedtail') S.leaving = {side: w.slice(0, 2), by: w};
          act = {by: w, mv, target: foe, hits: 0, last: false, seen: e.includes('[notarget]') ? false : undefined, locked: from === 'lockedmove'};
          if (!from || from === 'lockedmove' || from === 'ability: Dancer') { if (S.dozing === w) S.dozing = null; else add(S.moved, w); S.acted.set(w, S.turn); S.truant.add(w); }  // runMove; a called move goes through useMove only
          if (!from || from === 'lockedmove') S.gained.delete(w);
          const presses = foe && S.pressure.has(foe) && !S.fainted.has(foe);
          if (from.startsWith('move: ') && presses && mv.exists && !['self', 'allySide', 'allyTeam'].includes(mv.target)) { add(S.uses, w + '|' + toID(from.slice(6))); S.paid.push([w + '|' + toID(from.slice(6)), foe]); }  // the caller pays
          if (!from) {
            const pressured = presses && mv.exists && mv.target !== 'self' && !['allySide', 'allyTeam'].includes(mv.target) &&
              (id !== 'curse' || (S.tera.has(w) ? S.tera.get(w) === 'Ghost' : dex.species.get(S.formes.get(w) || S.details.get(w)).types.includes('Ghost')));  // otherwise Curse is for the user itself
            S.lastUser.set(w.slice(0, 2), w);
            if (['wish', 'healingwish', 'lunardance'].includes(id) && !S.slots.has(w.slice(0, 2) + '|' + id)) S.slots.set(w.slice(0, 2) + '|' + id, {by: w, ...at});
            add(S.uses, w + '|' + id, pressured ? 2 : 1); if (pressured) S.paid.push([w + '|' + id, foe]); S.last.set(w, id); if (id !== 'struggle') S.chosen.set(w, id);
            if (id === 'sleeptalk' && S.sleep.has(w) && S.slept.get(w) !== S.turn) { S.sleep.get(w).attempts++; S.slept.set(w, S.turn); }
          }
          break;
        }
        case 'cant': {
          const w = who(e[2]);
          S.recharge.delete(w); S.bond.delete(w);
          if (e[3] === 'slp' && S.sleep.has(w) && S.slept.get(w) !== S.turn) { S.sleep.get(w).attempts++; S.slept.set(w, S.turn); }
          if (!/^ability: (Damp|Dazzling|Queenly Majesty|Armor Tail)$/.test(e[3])) {  // those stop a move that has been announced
            add(S.moved, w); S.acted.set(w, S.turn);
            if (['recharge', 'ability: Truant'].includes(e[3])) S.truant.delete(w); else if (!['slp', 'frz'].includes(e[3])) S.truant.add(w);
          }
          S.result.set(w, {turn: S.turn, ok: e[3] === 'recharge' ? null : false});
          if (e[3] === 'slp') S.dozing = w;  // Sleep Talk may follow: the same action
          break;
        }
        case '-miss': case '-immune': case '-notarget': if (act && !act.hits && act.seen === undefined) act.seen = false; break;
        case '-mustrecharge': S.recharge.set(who(e[2]), S.turn); break;
        case '-singlemove': if (toID(e[3].replace(/^move: /, '')) === 'destinybond') S.bond.add(who(e[2])); break;
        case '-message': if (act && /^Sleep Clause Mod activated/.test(e[2])) act.seen = false; break;
        case '-boost': case '-unboost': if (act && act.mv.category === 'Status' && act.mv.boosts && who(e[2]) === (act.mv.target === 'self' ? act.by : act.target)) { act.seen = Number(e[4]) !== 0 || act.seen === true; } break;
        case '-prepare': if (act && act.by === who(e[2])) { act.seen = null; act.charging = true; } break;
        case '-anim': if (act && act.charging) { act.charging = false; act.seen = undefined; } break;  // at once, with a Power Herb or in the sun
        case '-singleturn': {
          const w = who(e[2]);
          if (!act || act.by !== w || !act.mv.stallingMove) break;
          const s = S.stall.get(w);
          S.stall.set(w, {turn: S.turn, counter: s && s.turn === S.turn - 1 ? Math.min(729, 3 * s.counter) : 3});
          break;
        }
        case '-item': {
          if (e.some(x => /^\[from\] ?ability: Frisk/.test(x))) break;
          const w = who(e[2]);
          const robbed = e.some(x => /^\[from\] ?ability: (Magician|Pickpocket)/.test(x)) && e.find(x => x.startsWith('[of]'));  // no -enditem for the victim
          if (robbed) S.held.set(who(robbed.slice(4).trim()), '');
          S.held.set(w, toID(e[3]));
          S.gained.add(w); if (toID(e[3]) === 'lightclay' && e.includes('[from] move: Trick')) S.clay.add(S.active.get(w.startsWith('p1') ? 'p2' : 'p1'));
          if (e.some(x => /^\[from\] ?(ability: Harvest|move: Recycle)/.test(x))) S.lastItem.delete(w);
          break;
        }
        case '-hitcount': if (act) { act.hits = Number(e[3]); act.counted = true; } break;
        case '-fail': {
          if (act && !act.hits && act.seen === undefined) act.seen = ['synthesis', 'moonlight', 'morningsun', 'shoreup'].includes(act.mv.id) ? null : false;  // these return NOT_FAIL
          const w = who(e[2]), id = S.last.get(w), slot = w.slice(0, 2) + '|' + id;
          if (S.slots.has(slot) && S.slots.get(slot).by === w && S.slots.get(slot).turn === S.turn) S.slots.delete(slot);
          break;
        }
        case '-heal': {
          const from = e.find(x => x.startsWith('[from] move: '));
          if (e.includes('[from] ability: Poison Heal') && S.tox.has(who(e[2]))) S.tox.set(who(e[2]), S.tox.get(who(e[2])) + 1);
          if (from) S.slots.delete(e[2].slice(0, 2) + '|' + toID(from.slice(13)));
          break;
        }
        case 'replace': {  // Illusion is over: what happened since the switch happened to this one
          const w = who(e[2]), mask = S.active.get(w.slice(0, 2)), then = S.before.get(mask);
          if (!mask || mask === w || !then) break;
          for (const [k, foe] of S.paid) if (foe === mask) add(S.uses, k, -1);  // no Pressure after all
          S.paid = S.paid.filter(x => x[1] !== mask);
          add(S.attacked, w, (S.attacked.get(mask) || 0) - then.get('hits')); S.attacked.set(mask, then.get('hits'));
          for (const [k, n] of [...S.uses]) if (k.startsWith(mask + '|')) { const was = then.get(k) || 0; if (n > was) add(S.uses, w + k.slice(mask.length), n - was); S.uses.set(k, was); }
          for (const m of [S.recharge, S.bond, S.sub, S.since, S.moved, S.last, S.chosen, S.result, S.stall, S.acted, S.conf, S.gained, S.chipped]) {
            if (m instanceof Set) { if (m.delete(mask)) m.add(w); } else if (m.has(mask)) { m.set(w, m.get(mask)); m.delete(mask); }
          }
          for (const [k, v] of [...S.starts]) if (k.startsWith(mask + '|')) { S.starts.delete(k); S.starts.set(w + k.slice(mask.length), v); }
          S.active.set(w.slice(0, 2), w); S.details.set(w, e[3].split(', ')[0]);
          if (act && act.by === mask) act.by = w;
          if (act && act.target === mask) act.target = w;
          break;
        }
        case 'faint': leaves(who(e[2])); S.fainted.add(who(e[2])); S.faints[e[2].slice(0, 2)]++; break;
        case '-transform': S.transformed.add(who(e[2])); S.attacked.set(who(e[2]), S.attacked.get(who(e[3])) || 0); break;
        case '-formechange': S.formes.set(who(e[2]), e[3].split(', ')[0]); break;
        case 'detailschange': S.formes.delete(who(e[2])); S.details.set(who(e[2]), e[3].split(', ')[0]); break;
        case '-terastallize': S.tera.set(who(e[2]), e[3]); if (S.formes.get(who(e[2])) === 'Morpeko-Hangry') S.details.set(who(e[2]), 'Morpeko-Hangry'); break;  // it stays hungry, without a message
        case '-damage':
          if (e.includes('[from] confusion')) { add(S.moved, who(e[2])); S.acted.set(who(e[2]), S.turn); S.truant.add(who(e[2])); S.result.set(who(e[2]), {turn: S.turn, ok: false}); }  // it hit itself instead of moving
          if (act && who(e[2]) === act.target && !e.some(x => x.startsWith('[from]'))) { act.hits++; act.last = true; }
          if (e.includes('[from] psn') && S.tox.has(who(e[2]))) S.tox.set(who(e[2]), S.tox.get(who(e[2])) + 1);
          break;
        case '-status':
          if (e[3] === 'tox') S.tox.set(who(e[2]), 0); else S.tox.delete(who(e[2]));
          if (e[3] === 'slp') S.sleep.set(who(e[2]), {attempts: 0, rest: e.slice(4).some(x => x === '[from] move: Rest'), ...at});
          break;
        case '-curestatus': S.tox.delete(who(e[2])); if (e[3] === 'slp') S.sleep.delete(who(e[2])); break;
        case '-start': {
          const w = who(e[2]), eff = toID(e[3].replace(/^(move|ability|item): /, ''));
          // started after the Pokemon had moved: it lasts a turn longer, for the turn that is over does not count (moves.ts: taunt, encore, disable)
          const late = S.acted.get(w) === S.turn && !(eff === 'disable' && e.some(x => /ability: Cursed Body/.test(x))) && !(eff === 'taunt' && (S.since.get(w) || {}).turn === S.turn);
          S.starts.set(w + '|' + eff, {...at, late});
          if (eff === 'substitute') { S.chipped.delete(w); S.sub.delete(w); }
          if (eff === 'disable' && e[4]) S.target.set(w + '|disable', toID(e[4]));
          if (eff === 'encore') S.target.set(w + '|encore', S.last.get(w));
          if (eff === 'confusion' && e.includes('[fatigue]')) { S.locked.delete(w); if (act && act.by === w) act.over = true; }
          if (eff === 'futuresight' || eff === 'doomdesire') S.slots.set((w.startsWith('p1') ? 'p2' : 'p1') + '|futuremove', {by: w, move: eff, ...at});
          if (eff === 'confusion') S.conf.set(w, 0);
          if (eff === 'typechange' && e[4]) { S.types.set(w, e[4]); S.starts.get(w + '|typechange').ability = e.some(x => /ability: (Protean|Libero)/.test(x)); }
          if (eff.startsWith('perish')) S.perish.set(w, Number(eff.slice(6)));
          break;
        }
        case '-activate': {
          const w = who(e[2]);
          if (act && w === act.target && e[3] === 'move: Substitute' && e.includes('[damage]')) { act.hits++; act.last = false; S.chipped.add(w); }  // the substitute took the hit
          if (act && w === act.target && /^ability: (Disguise|Ice Face)$/.test(e[3]) && !act.hits) { act.hits++; act.last = true; }  // a hit without damage
          if (act && w === act.target && /^(move: )?(Protect|Max Guard|Quick Guard|Wide Guard)$/.test(e[3])) act.seen = null;
          if (e[3] === 'item: Leppa Berry' && e[4]) S.uses.set(w + '|' + toID(e[4]), Math.max(0, (S.uses.get(w + '|' + toID(e[4])) || 0) - 10));
          if (toID(e[3]) === 'confusion' && S.conf.has(w)) S.conf.set(w, S.conf.get(w) + 1);
          if (toID(e[3]) === 'trapped' || TRAP_IDS.has(toID(e[3].replace('move: ', '')))) S.trapper.set(w, S.active.get(w.startsWith('p1') ? 'p2' : 'p1'));
          if (TRAP_IDS.has(toID(e[3].replace('move: ', '')))) S.starts.set(w + '|' + toID(e[3].replace('move: ', '')), at);
          break;
        }
        case '-end': {
          const w = who(e[2]), eff = toID((e[3] || '').replace(/^(move|ability|item): /, ''));
          S.starts.delete(w + '|' + eff);
          if (act && w === act.target && eff === 'substitute') { act.hits++; act.last = false; }
          if (eff === 'futuresight' || eff === 'doomdesire') { settle(); act = {by: null, mv: dex.moves.get(eff), target: w, hits: 0, last: false}; }
          if (eff === 'confusion') S.conf.delete(w);
          if (eff === 'futuresight' || eff === 'doomdesire') S.slots.delete(w.slice(0, 2) + '|futuremove');
          break;
        }
        case '-enditem': {
          const w = who(e[2]), from = e.find(x => x.startsWith('[from]'));
          S.held.set(w, ''); S.lostItem.add(w); if (toID(e[3]) === 'lightclay') S.clay.add(w);
          if (!from && toID(e[3]) !== 'airballoon') S.lastItem.set(w, toID(e[3]));
          if (e.includes('[eat]')) S.eaten.add(w);
          if (from === '[from] stealeat') S.eaten.add(who(e.find(x => x.startsWith('[of]')).slice(4).trim()));
          break;
        }
        case '-ability':
          if (toID(e[3]) === 'pressure') S.pressure.add(who(e[2]));
          if (toID(e[3]) === 'neutralizinggas') S.gas.add(who(e[2]));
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
          const by = S.lastUser.get(e[2].slice(0, 2));
          S.sides.set(k, at); S.setter.set(k, by);
          S.clayThen.set(k, S.held.has(by) ? S.held.get(by) === 'lightclay' : null);  // null: it still had the item it came with
          break;
        }
        case '-sideend': S.sides.delete(e[2].slice(0, 2) + '|' + toID(e[3].replace(/^move: /, ''))); break;
        case '-swapsideconditions': {
          const other = m => new Map([...m].map(([k, v]) => [(k.startsWith('p1') ? 'p2' : 'p1') + k.slice(2), v]));
          S.sides = other(S.sides); S.setter = other(S.setter); S.clayThen = other(S.clayThen);  // a screen keeps the length its setter's Light Clay gave it
          break;
        }
        default:
      }
    }
  }
  settle();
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
  p.timesAttacked = S.attacked.get(w) || 0;
  p.lastItem = S.lastItem.get(w) || ''; p.ateBerry = S.eaten.has(w);
  p.usedItemThisTurn = false;  // starting the battle may have set it
  if (!p.isActive) return;
  p.volatiles = {};
  p.statsRaisedThisTurn = p.statsLoweredThisTurn = false;  // starting the battle may have set them
  const since = S.since.get(w) || {turn: 0, afterUpkeep: false};
  p.activeTurns = Math.max(0, turn - since.turn);
  p.activeMoveActions = S.moved.get(w) || 0;
  const last = S.last.get(w);
  if (last) { p.lastMove = battle.dex.getActiveMove(last); p.lastMoveUsed = p.lastMove; }
  const effects = [...m.effects];
  if (S.starts.has(w + '|substitute') && !m.effects.has('SUBSTITUTE')) effects.push(['SUBSTITUTE', 1]);  // passed on by Shed Tail
  for (const [eff, count] of effects) {
    if (eff === 'DESTINY_BOND' && !S.bond.has(w)) continue;  // it has acted since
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
        sourceEffect: battle.dex.getActiveMove(eff === 'PARTIALLY_TRAPPED' ? 'wrap' : toID(eff)),  // as in a battle: a plain move is lost when the battle is copied
        duration: left.length ? left[Math.floor(prng.random() * left.length)] - passed : 1, boundDivisor: foe.item === 'bindingband' ? 6 : 8});  // without it the trap does no damage
      continue;
    }
    const v = VOL[eff];
    if (!v) no('volatile ' + eff);
    const [id, full] = v;
    const st = p.volatiles[id] = battle.initEffectState({id, name: battle.dex.conditions.get(id).name, target: p, source: foe, sourceSlot: foe.getSlot()});
    const at = S.starts.get(w + '|' + id) || S.starts.get(w + '|' + toID(eff)) || since;
    if (full) st.duration = Math.max(1, full + (at.late && ['taunt', 'encore', 'disable'].includes(id) ? 1 : 0) - elapsed(at, turn));
    if (id === 'noretreat') p.volatiles['trapped'] = battle.initEffectState({id: 'trapped', name: 'trapped', target: p, source: p, sourceSlot: p.getSlot()});
    const maker = id === 'substitute' && side.pokemon.find(x => x.fullname === S.sub.get(w)) || p, whole = Math.floor(maker.maxhp / 4);
    if (id === 'substitute') st.hp = S.chipped.has(w) ? 1 + Math.floor(prng.random() * Math.max(1, whole - 1)) : whole;  // the log does not say how much a hit took off
    if (id === 'confusion') {
      const tries = S.conf.get(w) || 0;
      const opts = [2, 3, 4, 5].filter(x => x > tries);
      st.time = (opts.length ? opts[Math.floor(prng.random() * opts.length)] : tries + 1) - tries;
    }
    if (id === 'encore' || id === 'disable') {
      const move = S.target.get(w + '|' + id) || last;
      if (!move) no(id + ' without a last move');
      st.move = move;
    }
    if (id === 'leechseed' || id === 'attract' || id === 'trapped') { st.source = foe; st.sourceSlot = foe.getSlot(); }
  }
  if (S.types.has(w)) { const ty = S.types.get(w).split('/'); p.setType(ty); p.apparentType = ty.join('/'); }
  // Slow Start counts down in the ability's state at the end of each turn, but not of the one it came in; it starts anew when Neutralizing Gas leaves
  if (p.ability === 'slowstart') {
    const at = S.starts.get(w + '|slowstart');
    p.abilityState.counter = at ? Math.max(0, 5 - (turn - at.turn) + (at.afterUpkeep || at.turn === since.turn ? 1 : 0)) : 0;
  }
  if (last && p.item && battle.dex.items.get(p.item).isChoice && p.activeMoveActions > 0 && !S.gained.has(w)) {
    p.volatiles['choicelock'] = battle.initEffectState({id: 'choicelock', target: p, move: S.chosen.get(w) || last});
  }
  const stall = S.stall.get(w), result = S.result.get(w);
  if (stall && stall.turn === turn - 1) p.volatiles['stall'] = battle.initEffectState({id: 'stall', target: p, counter: stall.counter, duration: 1});
  p.moveThisTurnResult = undefined;
  p.moveLastTurnResult = result && result.turn === turn - 1 ? result.ok : undefined;
  for (const k of S.starts.keys()) {  // volatiles the tracker does not keep (ability starts such as Flash Fire)
    if (!k.startsWith(w + '|')) continue;
    const id = k.slice(w.length + 1);
    if (id === 'flashfire' && !p.volatiles[id]) p.volatiles[id] = battle.initEffectState({id, target: p});
  }
  const fallen = [...S.starts.keys()].find(k => k.startsWith(w + '|fallen'));
  const turned = !!(S.starts.get(w + '|typechange') || {}).ability;
  if (p.ability === 'supremeoverlord') p.abilityState.fallen = fallen ? Number(fallen.slice(-1)) : 0;
  if (['protean', 'libero'].includes(p.ability) && turned) p.abilityState[p.ability] = true;  // once until it leaves the field
  if (!own) p.shown = {fallen: fallen ? Number(fallen.slice(-1)) : 0, turned, chosen: S.chosen.get(w) || ''};  // for worlds.resample, which draws the ability and the item and takes this away
  if (S.recharge.get(w) === turn - 1) p.volatiles['mustrecharge'] = battle.initEffectState({id: 'mustrecharge', target: p, duration: 1});
  if (/^embodyaspect/.test(p.ability) && p.terastallized) p.abilityState.embodied = true;
  if (p.ability === 'truant' && S.truant.has(w)) p.volatiles['truant'] = battle.initEffectState({id: 'truant', target: p});
  const locked = S.locked.get(w), charging = S.charging.get(w);
  if (!own && locked && locked.turn === turn - 1 && p.status !== 'slp') {  // it goes on for 2 or 3 turns in all
    p.volatiles['lockedmove'] = battle.initEffectState({id: 'lockedmove', target: p, duration: 1, move: locked.move, trueDuration: locked.n === 1 && prng.random() < 0.5 ? 2 : 1});
  }
  if (!own && charging && charging.turn === turn - 1) {
    p.volatiles['twoturnmove'] = battle.initEffectState({id: 'twoturnmove', target: p, duration: 1, move: charging.move});
    p.volatiles[charging.move] = battle.initEffectState({id: charging.move, target: p});
  }
  // an opponent's ability may still be a placeholder: worlds.resample removes it again if another one is drawn
  if ((p.ability === 'unburden' || !own) && !p.item && S.lostItem.has(w)) p.volatiles['unburden'] = battle.initEffectState({id: 'unburden', target: p});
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
    s.totalFainted = S.faints[s.id];  // more than are missing after a Revival Blessing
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
      const by = who && battle.sides.find(x => x.pokemon.some(y => y.fullname === who)), setter = by && by.pokemon.find(x => x.fullname === who);  // on the other side after a Court Change
      const then = S.clayThen.get(k), clay = !!setter && (then ?? (S.clay.has(who) || !S.held.has(who) && setter.item === 'lightclay'));
      st.duration = fieldDuration(full, at, turn, S, id !== 'tailwind' && clay);
      if (id !== 'tailwind' && setter && ['reflect', 'lightscreen', 'auroraveil'].includes(id)) {
        const passed = elapsed(at, turn);
        if (passed >= full || (by === own && clay)) st.duration = Math.max(1, 8 - passed);
        else if (by !== own) st.shown = {setter: who, passed, clay: then ?? (S.clay.has(who) || null)};  // worlds.resample draws the setter's item
      }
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
  for (const s of battle.sides) {  // as addVolatile links them: the trap ends when the one who set it leaves
    const p = s.active[0], foe = s.foe.active[0], trap = p.volatiles['trapped'];
    if (!trap || trap.source !== foe) continue;
    Object.assign(trap, {linkedPokemon: [foe], linkedStatus: 'trapper'});
    foe.volatiles['trapper'] = battle.initEffectState({id: 'trapper', name: 'trapper', target: foe, source: p, sourceSlot: p.getSlot(), linkedPokemon: [p], linkedStatus: 'trapped'});
  }
  if (faint) {  // as at the end of Battle.runAction: the turn ends once the replacements are in
    if (!S.afterUpkeep) no('a faint before the end of the turn');
    battle.queue.clear();
    battle.midTurn = true;
    for (const s of battle.sides) {
      const p = s.active[0];
      if (p.hp > 0) { p.activeTurns = Math.max(0, p.activeTurns - 1); p.moveThisTurnResult = p.moveLastTurnResult; }  // the coming turn takes it over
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
