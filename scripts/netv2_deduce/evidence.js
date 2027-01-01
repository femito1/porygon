'use strict';
// DEDUCE (docs/council/astra-20261227/DECISION-9.md, section 2): what a battle has shown about the sets of the opposing Pokemon, beyond the moves, abilities and items that were named in it.
// It reads ONE player's own message stream, as a client gets it, and nothing else. Every observation becomes a test that a set of the library passes or fails; whatever is not clearly covered gives no evidence.
// Sources: item (the one it came with, also after it was lost), hazard, heal, orb (effects that came or stayed away), choice (two freely chosen moves in one stay), order (who moved first), damage (Showdown's own rolls).
const {Dex, PRNG, toID} = require('../../fastenv/js/ps');
const E = require('../../fastenv/js/encoder_v2');

const dex = Dex.forFormat('gen9randombattle');
const KEEP = 0.95;  // the draw is KEEP x the sets that fit the evidence + (1 - KEEP) x the usual ones
const CHOICE = new Set(['choiceband', 'choicespecs', 'choicescarf']);
const who = id => id.slice(0, 2) + ': ' + id.slice(id.indexOf(':') + 2);  // 'p1a: Name' -> 'p1: Name'
const combo = s => `${s.item}|${s.ability}|${s.evs.join()}|${s.ivs.join()}`;
const from = e => (e.find(x => x.startsWith('[from]')) || '').slice(6).trim();
const owner = e => { const x = e.find(y => y.startsWith('[of]')); return x ? who(x.slice(4).trim()) : null; };

// Base power, type or target depend on something that is not known exactly, or the hit is not a plain one.
const HARD_MOVES = new Set(['beatup', 'ragefist', 'lastrespects', 'payback', 'avalanche', 'boltbeak', 'fishiousrend', 'stompingtantrum', 'temperflare', 'lashout', 'ficklebeam', 'furycutter', 'echoedvoice', 'round', 'rollout', 'iceball',
  'eruption', 'waterspout', 'dragonenergy', 'flail', 'reversal', 'gyroball', 'electroball', 'struggle', 'fling', 'naturalgift', 'spitup', 'revenge', 'assurance', 'retaliate', 'focuspunch', 'shellsidearm',
  'brickbreak', 'psychicfangs', 'ragingbull', 'photongeyser', 'fusionbolt', 'fusionflare', 'pollenpuff', 'burnup', 'doubleshock', 'explosion', 'selfdestruct', 'mistyexplosion', 'terastarstorm']);
// A candidate with one of these has strength, speed or priority that depends on more than what is rebuilt here: no verdict about it.
const HARD_DAMAGE = new Set(['supremeoverlord', 'stakeout', 'analytic', 'slowstart', 'flashfire', 'libero', 'protean', 'electromorphosis', 'windpower', 'parentalbond', 'rivalry', 'battlebond', 'neutralizinggas', 'illusion', 'imposter', 'truant', 'defeatist']);
const HARD_SPEED = new Set(['unburden', 'slowstart', 'quickdraw', 'stall', 'myceliummight', 'neutralizinggas', 'illusion', 'imposter', 'truant']);
const HARD_ITEMS = new Set(['custapberry', 'quickclaw', 'laggingtail', 'fullincense', 'micleberry', 'metronome', 'boosterenergy']);
const PLAIN = new Set(['-crit', '-supereffective', '-resisted']);  // what may stand between a move and its damage
const TRICKS = /^move: (Trick|Switcheroo)$/, THEFT = /^(ability: (Magician|Pickpocket)|move: (Thief|Covet))$/;

/** Give the Pokemon `p` of a rebuilt battle the candidate set `s` (as worlds.resample does). */
function install(battle, p, s) {
  p.set.item = s.item; p.item = toID(s.item); p.itemState = battle.initEffectState({id: p.item, target: p});
  p.set.ability = s.ability; p.baseAbility = p.ability = toID(s.ability); p.abilityState = battle.initEffectState({id: p.ability, target: p});
  const spread = a => ({hp: a[0], atk: a[1], def: a[2], spa: a[3], spd: a[4], spe: a[5]});
  p.set.evs = spread(s.evs); p.set.ivs = spread(s.ivs);
  const stats = battle.spreadModify(p.species.baseStats, p.set);
  p.baseStoredStats = stats;
  for (const k of ['atk', 'def', 'spa', 'spd', 'spe']) p.storedStats[k] = stats[k];
  p.speed = p.storedStats.spe;
}

/** HP that a single hit of `id` can take off, lowest roll first, by Showdown's own calculation (the events of useMove that change the move, then getDamage). */
function rolls(battle, source, target, id, crit) {
  const out = [], real = battle.randomizer;
  for (let r = 15; r >= 0; r--) {
    const move = battle.dex.getActiveMove(id);
    battle.setActiveMove(move, source, target);
    battle.singleEvent('ModifyType', move, null, source, target, move, move);
    battle.singleEvent('ModifyMove', move, null, source, target, move, move);
    battle.runEvent('ModifyType', source, target, move, move);
    battle.runEvent('ModifyMove', source, target, move, move);
    move.willCrit = crit;
    move.hit = 1;
    battle.randomizer = x => battle.trunc(battle.trunc(x * (100 - r)) / 100);
    try { out.push(battle.actions.getDamage(source, target, move, true)); } finally { battle.randomizer = real; }
    if (typeof out.at(-1) !== 'number') return null;
  }
  return out;
}

function priority(battle, p, id) {  // as in BattleQueue.resolveAction
  const move = battle.dex.getActiveMove(id);
  const own = battle.singleEvent('ModifyPriority', move, null, p, null, null, move.priority);
  return battle.runEvent('ModifyPriority', p, null, move, own);
}

class Evidence {
  /** `sources`: only these (all if null). */
  constructor(focal, username = null, sources = null) {
    this.focal = focal; this.username = username; this.sources = sources;
    this.own = ['p1', 'p2'][focal]; this.opp = ['p2', 'p1'][focal];
    this.messages = []; this.at = 0;  // the message being read, and the line in it
    this.mons = new Map(); this.active = {p1: null, p2: null}; this.conds = {p1: new Set(), p2: new Set()};
    this.request = null; this.stale = true;  // the last request of ours; whether our active Pokemon has changed in kind since
    this.room = false; this.gas = false; this.turn = 0;
    this.entry = null; this.act = null; this.rest = null; this.order = null; this.swap = null;
    this.why = new Map();
  }

  count(x) { this.why.set(x, (this.why.get(x) || 0) + 1); }

  mon(key) {
    if (!this.mons.has(key)) this.mons.set(key, {key, hp: 1, cond: '100/100', item: 'orig', known: null, seen: [], stay: 0, moves: new Set(), shown: new Set(), species: null, tera: null, off: null, odd: false, block: false, then: null, entered: false});
    return this.mons.get(key);
  }

  feed(messages) {  // the whole stream so far; what was read before is not read again
    for (let i = this.messages.length; i < messages.length; i++) {
      this.messages.push(messages[i]);
      if (messages[i].startsWith('|request|')) {
        const r = JSON.parse(messages[i].slice(9));
        if (r && r.side) { this.request = r; this.stale = this.changed = false; }
        continue;
      }
      const lines = messages[i].split('\n');
      for (this.at = 0; this.at < lines.length; this.at++) if (lines[this.at].startsWith('|')) this.line(lines[this.at].split('|'), lines);
    }
    return this;
  }

  sets(m) { const e = m.species && E.lib(9).species.get(E.setSpecies(9, toID(m.species))); return e ? e.sets : []; }

  /** Library sets of `m` that fit its own moves shown so far and the evidence. */
  left(m) { return this.sets(m).filter(s => (m.known === null || toID(s.item) === m.known) && [...m.shown].every(x => s.moves.includes(x)) && m.seen.every(x => x.ok(s))); }

  add(m, source, ok) {
    if (this.sources && !this.sources.includes(source)) return;
    m.seen.push({source, ok, turn: this.turn, stay: m.stay});
    this.count(source);
  }

  /** Whether `m` still holds the item it came with and that item works. */
  holds(m) { return m.key.startsWith(this.opp) && m.item === 'orig' && !m.off && !m.odd && !this.room && !m.embargo; }

  reveal(key, item) {  // `key` holds `item` now
    const m = this.mon(key);
    if (!key.startsWith(this.opp) || m.item !== 'orig' || m.off || (this.sources && !this.sources.includes('item'))) return;
    if (m.known !== null) { if (m.known !== toID(item)) m.off = 'two items'; return; }  // one of the two was a disguise
    m.known = toID(item); this.count('item');
  }

  /** The battle as it stood just before line `at` of message `n`, with our side as the last request gave it. null if it cannot be rebuilt. */
  before(n, at) {
    if (this.stale || !this.request) return null;
    const {importRun} = require('../netv2_ledger/importer');  // late: worlds.js and importer.js load each other
    const r = JSON.parse(JSON.stringify(this.request)), list = r.side.pokemon, i = list.findIndex(x => x.ident === this.active[this.own]);
    if (i < 0) return null;
    if (list.some(x => x.baseAbility === 'illusion') && (this.changed || !list[i].active)) return null;  // the log may name the shape that our own Zoroark wears
    [list[0], list[i]] = [list[i], list[0]];
    for (const x of list) { const m = this.mons.get(x.ident); x.active = x === list[0]; if (m && m.condAt) x.condition = m.condAt; if (m && m.tera) x.terastallized = m.tera; }
    const req = {active: [{moves: list[0].moves.map(id => ({move: id, id: toID(id), pp: 8, maxpp: 16, target: 'normal', disabled: false}))}], side: r.side};
    try {
      const run = importRun([...this.messages.slice(0, n), this.messages[n].split('\n').slice(0, at).join('\n'), `|request|${JSON.stringify(req)}`], this.focal, [1, 2, 3, 4], new PRNG([5, 6, 7, 8]), this.username, true);
      const battle = run.sim.battle, source = battle.sides[1 - this.focal].active[0], target = battle.sides[this.focal].active[0];
      return source.transformed || target.transformed ? null : {battle, source, target};
    } catch (error) { this.count('not rebuilt: ' + String(error.message).slice(0, 60)); return null; }
  }

  /** Ask `verdict(set)` once for every different item, ability and spread; null: no verdict. Nothing is learnt when all answers are the same yes. */
  judge(m, source, verdict) {
    const said = new Map();
    for (const s of this.sets(m)) { const k = combo(s); if (!said.has(k)) said.set(k, verdict(s)); }
    if ([...said.values()].some(x => x === false)) this.add(m, source, s => said.get(combo(s)) !== false);
    else this.count(source + ': all fit');
  }

  /** Is there anything to learn about the item of `m`? */
  open(m) { return this.holds(m) && m.known === null && !this.gas && new Set(this.left(m).map(s => s.item)).size > 1; }

  settle() {  // the effects of a switch and of a move are over
    const n = this.entry, a = this.act;
    this.entry = this.act = null;
    if (n) {
      const m = this.mon(n.key);
      if (this.holds(m) && m.known === null) {
        if (n.rocks && !n.hurt && m.hp > 0) this.add(m, 'hazard', s => s.item === 'heavydutyboots' || s.ability === 'magicguard');
        this.add(m, 'item', s => s.item !== 'airballoon' || s.ability === 'klutz');  // it would have been announced
      }
    }
    if (a && a.dealt && !a.odd) {
      const m = this.mon(a.by);
      if (this.holds(m) && m.known === null && m.hp > 0) this.add(m, 'orb', s => s.item !== 'lifeorb' || ['magicguard', 'sheerforce', 'klutz'].includes(s.ability));
    }
  }

  line(e, lines) {
    const k = e[1];
    if (this.act && k.startsWith('-') && !(k === '-damage' && !from(e)) && !PLAIN.has(k)) this.act.plain = false;
    if (k === 'move' || k === 'cant' || k === 'turn' || k === 'upkeep' || k === '' || ((k === 'switch' || k === 'drag') && !(this.entry && this.entry.key.slice(0, 2) !== e[2].slice(0, 2)))) this.settle();
    if (k === 'move' || k === 'cant' || k === 'switch' || k === 'drag' || k === 'turn') this.rest = null;
    const f = from(e), item = f.startsWith('item: ') ? f.slice(6) : null;
    if (item && e[2]) this.reveal(owner(e) || who(e[2]), item);
    switch (k) {
      case '': {  // the end of the turn begins (or the turn: then a move or a switch follows, and this is forgotten)
        const key = this.active[this.opp], m = key && this.mons.get(key);
        this.rest = m && m.hp > 0 ? {key, full: m.hp >= 1, healed: false} : null;
        break;
      }
      case 'upkeep': {
        const r = this.rest, m = r && this.mon(r.key); this.rest = null;  // a Heal Block that ends in these effects may still have held when Leftovers would have come
        if (r && !r.full && !r.healed && m.hp > 0 && !m.block && this.holds(m) && m.known === null) this.add(m, 'heal', s => !['leftovers', 'blacksludge'].includes(s.item) || s.ability === 'klutz');
        for (const x of this.mons.values()) if (x.unblock) x.block = x.unblock = false;
        break;
      }
      case 'turn': this.turn = Number(e[2]); this.order = {first: null, odd: false}; break;
      case 'switch': case 'drag': {
        const key = who(e[2]), m = this.mon(key), old = this.active[key.slice(0, 2)] && this.mons.get(this.active[key.slice(0, 2)]);
        if (old) { old.moves = new Set(); old.odd = old.block = old.embargo = false; }
        this.active[key.slice(0, 2)] = key;
        m.stay++; m.moves = new Set(); m.odd = m.block = m.embargo = false; m.species = e[3].split(', ')[0]; m.then = {item: m.item, known: m.known};
        this.health(m, e[4]);
        if (key.startsWith(this.own)) this.changed = true;
        if (key.startsWith(this.opp)) this.entry = {key, rocks: this.conds[this.opp].has('stealthrock'), hurt: false};
        if (this.order && !this.order.first) this.order.odd = true;  // after the first move (U-turn) it no longer matters who came in
        break;
      }
      case 'replace': {  // a disguise is over: what was learnt in this stay was not about the Pokemon that it showed
        const w = this.mon(who(e[2])), mask = this.active[w.key.slice(0, 2)] && this.mon(this.active[w.key.slice(0, 2)]);
        if (mask && mask !== w) {
          mask.seen = mask.seen.filter(x => x.stay !== mask.stay);
          if (mask.then) { mask.item = mask.then.item; mask.known = mask.then.known; }
          if (mask.shownStay === mask.stay) for (const x of mask.shownIn) mask.shown.delete(x);
          w.hp = mask.hp; w.cond = mask.cond;
        }
        w.off = 'a disguise'; w.species = e[3].split(', ')[0];
        this.active[w.key.slice(0, 2)] = w.key; this.entry = this.act = this.rest = null; if (this.order) this.order.odd = true;
        break;
      }
      case 'move': this.move(e); break;
      case 'cant': if (this.order && !this.order.first) this.order.odd = true; break;
      case '-damage': case '-heal': case '-sethp': {
        const key = who(e[2]), m = this.mon(key), was = m.cond;
        if (k === '-damage' && f === 'Stealth Rock' && this.entry && this.entry.key === key) this.entry.hurt = true;
        if (k === '-damage' && /^(Stealth Rock|Spikes)$/.test(f) && this.holds(m) && m.known === null) this.add(m, 'hazard', s => s.item !== 'heavydutyboots');
        if (k === '-heal' && item && this.rest && this.rest.key === key) this.rest.healed = true;
        this.health(m, e[3]);
        if (this.rest && this.rest.key === key && m.hp >= 1) this.rest.full = true;
        if (k === '-damage' && !f && this.act && key === this.active[this.own] && this.act.by.startsWith(this.opp)) {
          if (!this.act.dealt && this.act.plain) this.damage(this.act, m, was);
          this.act.dealt = true;
        }
        if (this.act && key === this.act.by && m.hp <= 0) this.act.odd = true;
        break;
      }
      case 'faint': Object.assign(this.mon(who(e[2])), {hp: 0, tera: null}); if (this.act && this.act.by === who(e[2])) this.act.odd = true; break;
      case '-status': { const m = this.mon(who(e[2])); m.cond = `${m.cond.split(' ')[0]} ${e[3]}`; break; }
      case '-curestatus': { const m = this.mon(who(e[2])); m.cond = m.cond.split(' ')[0]; break; }
      case '-cureteam': for (const m of this.mons.values()) if (m.key.slice(0, 2) === e[2].slice(0, 2) && m.hp > 0) m.cond = m.cond.split(' ')[0]; break;
      case '-singleturn': this.mon(who(e[2])).single = this.turn; break;  // Roost takes the Flying type away until the turn ends
      case '-crit': if (this.act) this.act.crit = true; break;
      case '-enditem': case '-item': this.items(k, e, f); break;
      case '-terastallize': {
        const m = this.mon(who(e[2])); m.tera = e[3];
        if (/^(Ogerpon|Terapagos)/.test(m.species || '') || e[3] === 'Stellar') m.odd = true;
        if (m.key.startsWith(this.own) && m.odd) this.stale = true;
        break;
      }
      case '-sidestart': this.conds[e[2].slice(0, 2)].add(toID(e[3].replace(/^move: /, ''))); break;
      case '-sideend': this.conds[e[2].slice(0, 2)].delete(toID(e[3].replace(/^move: /, ''))); break;
      case '-swapsideconditions': this.conds = {p1: this.conds.p2, p2: this.conds.p1}; break;
      case '-fieldstart': if (/Magic Room/.test(e[2])) this.room = true; if (/Wonder Room/.test(e[2])) this.wonder = true; break;
      case '-fieldend': if (/Magic Room/.test(e[2])) this.room = false; if (/Wonder Room/.test(e[2])) this.wonder = false; break;
      case '-ability': case '-endability': case '-transform': case '-formechange': case 'detailschange': {
        const m = this.mon(who(e[2]));
        if (k === '-ability' && toID(e[3]) === 'neutralizinggas') this.gas = true;
        if (k === '-transform') m.odd = true;
        else if (k === '-endability' || (k === '-ability' && f)) m.odd = true;  // not its own ability any more
        if (m.key.startsWith(this.own) && (k !== '-ability' || f)) this.stale = true;
        break;
      }
      case '-end': if (toID(e[3] || '') === 'abilityneutralizinggas' || toID(e[3] || '') === 'neutralizinggas') this.gas = false; if (toID(e[3] || '').endsWith('healblock')) this.mon(who(e[2])).unblock = true; if (this.act && /Substitute/.test(e[3] || '') && who(e[2]) === this.active[this.own]) this.act.dealt = true; break;
      case '-start': case '-activate': {
        const m = e[2] ? this.mon(who(e[2])) : null, x = toID((e[3] || '').replace(/^(move|ability|item): /, ''));
        if (!m) break;
        if (k === '-start' && x === 'healblock') m.block = true;
        if (x === 'embargo') m.embargo = true;
        if (k === '-start' && x === 'encore' && this.order) this.order.odd = true;
        if (['mummy', 'lingeringaroma', 'wanderingspirit', 'skillswap', 'powersplit', 'guardsplit', 'speedswap', 'powertrick', 'simplebeam', 'worryseed'].includes(x)) {
          for (const y of [m, owner(e) && this.mon(owner(e))]) if (y) { y.odd = true; if (y.key.startsWith(this.own)) this.stale = true; }
        }
        if (k === '-activate' && /^(item: |ability: Quick Draw)/.test(e[3] || '')) { if (e[3].startsWith('item: ')) this.reveal(m.key, e[3].slice(6)); if (this.order) this.order.odd = true; }
        if (k === '-activate' && x === 'poltergeist' && e[4]) this.reveal(m.key, e[4]);
        if (k === '-activate' && ['trick', 'switcheroo'].includes(x)) this.swap = {p1: this.active.p1, p2: this.active.p2, was: {p1: this.mon(this.active.p1).item, p2: this.mon(this.active.p2).item}};
        if (k === '-activate' && x === 'substitute' && this.act && m.key === this.active[this.own]) this.act.dealt = true;
        break;
      }
      default:
    }
  }

  health(m, text) {
    const [a, b] = text.split(' ')[0].split('/').map(Number);
    m.cond = text; m.hp = b ? a / b : 0;
  }

  items(k, e, f) {
    const m = this.mon(who(e[2])), foe = this.active[m.key.startsWith('p1') ? 'p2' : 'p1'];
    if (m.key.startsWith(this.own)) { this.stale = true; if (this.act) this.act.odd = true; }
    if (k === '-enditem') {
      this.reveal(m.key, e[3]);
      m.item = 'none';
      if (this.order && !this.order.first) this.order.odd = true;
      return;
    }
    if (/^ability: Frisk$/.test(f)) { this.reveal(m.key, e[3]); return; }
    if (TRICKS.test(f)) {  // what it gets is what the other one had
      const other = foe && this.mon(foe);
      if (other && this.swap && this.swap.was[other.key.slice(0, 2)] === 'orig' && other.known === null && !other.off && other.key.startsWith(this.opp)) { const now = other.item; other.item = 'orig'; this.reveal(other.key, e[3]); other.item = now; }
      m.item = 'foreign';
      return;
    }
    if (THEFT.test(f)) { const from_ = owner(e) || foe; if (from_) { this.reveal(from_, e[3]); this.mon(from_).item = 'none'; if (from_.startsWith(this.own)) this.stale = true; } m.item = 'foreign'; return; }
    if (/^(ability: Harvest|move: Recycle)$/.test(f)) { m.item = m.known !== null && m.known === toID(e[3]) ? 'orig' : 'foreign'; return; }
    if (!f) this.reveal(m.key, e[3]); else m.item = 'foreign';
  }

  move(e) {
    const key = who(e[2]), id = toID(e[3]), f = from(e), mv = dex.moves.get(id), m = this.mon(key), free = !f || f === 'lockedmove', mine = key.startsWith(this.own);
    for (const x of this.mons.values()) x.condAt = x.cond;  // for `before`
    if (!mine && !f && id !== 'struggle' && !m.odd) { if (m.stay !== m.shownStay) { m.shownStay = m.stay; m.shownIn = []; } if (!m.shown.has(id)) { m.shown.add(id); m.shownIn.push(id); } }
    // who moved first
    const o = this.order;
    if (o && free) {
      if (!o.first) o.first = {key, id, at: this.at, n: this.messages.length - 1, odd: o.odd};
      else if (o.first.key.slice(0, 2) !== key.slice(0, 2)) { this.order = null; if (!o.odd && !o.first.odd) this.first(o.first, {key, id}); }
    }
    if (!mine && free && id !== 'struggle') {
      if (!this.holds(m)) m.moves = new Set();
      else {
        m.moves.add(id);
        if (m.moves.size === 2 && m.known === null) this.add(m, 'choice', s => !CHOICE.has(s.item) || s.ability === 'klutz');
      }
    }
    this.act = mine || !mv.exists || mv.category === 'Status' || mv.flags.futuremove ? null : {by: key, id, mv, n: this.messages.length - 1, at: this.at, dealt: false, crit: false, plain: !f || f === 'lockedmove', odd: false};
  }

  first(a, b) {  // both moved in this turn, `a` first
    if (this.sources && !this.sources.includes('order')) return;
    const mine = a.key.startsWith(this.own) ? a : b, their = mine === a ? b : a, m = this.mon(their.key);
    if (!this.open(m)) return;
    const speed = s => `${s.item === 'choicescarf'}|${HARD_ITEMS.has(s.item)}|${s.ivs[5]}|${s.evs[5]}|${s.ability}`;
    if (new Set(this.left(m).map(speed)).size < 2) return;
    const now = this.active[this.own], then = this.active[this.opp];
    this.active[this.own] = mine.key; this.active[this.opp] = their.key;
    const w = this.before(a.n, a.at);
    this.active[this.own] = now; this.active[this.opp] = then;
    if (!w || w.source.fullname !== their.key || w.target.fullname !== mine.key) return;
    const {battle, source, target} = w;
    if (HARD_SPEED.has(target.ability) || HARD_ITEMS.has(target.item)) return;
    const ours = [priority(battle, target, mine.id), target.getActionSpeed()];
    this.judge(m, 'order', s => {
      if (HARD_SPEED.has(s.ability) || HARD_ITEMS.has(s.item)) return null;
      install(battle, source, s);
      const theirs = [priority(battle, source, their.id), source.getActionSpeed()];
      const d = theirs[0] !== ours[0] ? theirs[0] - ours[0] : theirs[1] - ours[1];
      return d === 0 || (d > 0) === (a === their);
    });
  }

  damage(act, target, was) {  // a single plain hit on our Pokemon: target.cond is its HP after it, `was` before
    if (this.sources && !this.sources.includes('damage')) return;
    const m = this.mon(act.by), mv = act.mv;
    if (!this.open(m) || mv.multihit || mv.damage || mv.damageCallback || mv.ohko || HARD_MOVES.has(act.id) || this.wonder || target.odd || target.single === this.turn || (m.tera === 'Stellar')) return;
    const [h0, max] = was.split(' ')[0].split('/').map(Number), [h1] = target.cond.split(' ')[0].split('/').map(Number), lost = h0 - (h1 || 0);
    if (!max || lost <= 0 || h1 === 1) return;  // at 1 HP something may have saved it
    const w = this.before(act.n, act.at);
    if (!w || w.source.fullname !== act.by || w.target.fullname !== target.key) return;
    if (w.target.volatiles['glaiverush'] || w.target.volatiles['substitute']) return;
    this.judge(m, 'damage', s => {
      if (HARD_DAMAGE.has(s.ability) || HARD_ITEMS.has(s.item)) return null;
      install(w.battle, w.source, s);
      const r = rolls(w.battle, w.source, w.target, act.id, act.crit);
      if (!r) return null;
      return h1 ? r.some(x => Math.max(1, x) === lost) : Math.max(...r) >= lost;
    });
  }

  /** The weights of the draw for the Pokemon `key` among the library's `sets`: {sets, weights, why}. `pool`: what would be drawn from as usual, by n. `view`: E.oppView of it. */
  weigh(key, sets, pool, view) {
    const m = this.mons.get(key), usual = why => ({sets: pool, weights: pool.map(s => s.n), why});
    if (!m) return usual('not followed');
    if (m.off) return usual(m.off);
    if (!m.seen.length && m.known === null) return usual('nothing seen');
    const fit = sets.filter(s => view.revealed.every(x => s.moves.includes(x)) && (view.tera === null || s.tera === view.tera) && (view.ability === null || s.ability === view.ability));
    if (!fit.length) return usual('shown: no set of the library');
    const good = fit.filter(s => (m.known === null || toID(s.item) === m.known) && m.seen.every(x => x.ok(s)));
    if (!good.length) return usual('no set is left');
    if (good.length === pool.length && good.every((s, i) => s === pool[i])) return usual('nothing new');
    const a = new Set(pool), b = new Set(good), N = pool.reduce((t, s) => t + s.n, 0), M = good.reduce((t, s) => t + s.n, 0);
    const both = sets.filter(s => a.has(s) || b.has(s));
    return {sets: both, weights: both.map(s => (b.has(s) ? KEEP * s.n / M : 0) + (a.has(s) ? (1 - KEEP) * s.n / N : 0)), why: null, good: b};
  }
}

/** Evidence of a growing stream, kept between calls: `store` is a Map of the caller's. */
function follow(store, name, stream, focal, username = null) {
  let x = store.get(name);
  if (x && x.last === stream) return x.feed(stream);  // the list that was compared last time, perhaps longer now (one decision asks once for every world)
  // Every message counts: two battles against the same opponent can share the first message and the last one that was read (found by Codex astra, 2027-01-01)
  if (!x || x.messages.length > stream.length || !x.messages.every((m, i) => m === stream[i])) { x = new Evidence(focal, username); store.set(name, x); }
  x.last = stream;
  return x.feed(stream);
}

module.exports = {Evidence, follow, rolls, install, KEEP};
