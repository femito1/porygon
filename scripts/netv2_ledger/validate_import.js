'use strict';
// In-process check of importer.js: random self-play; at random joint move requests, import from one player's stream and
// compare with the true battle field by field (own side exactly, the opponent's public fields, field and side conditions).
const {TrackedBattle} = require('../netv2_early_turn/clone');
const {Teams, PRNG} = require('../../fastenv/js/ps');
const {importRun, Unsupported} = require('./importer');

const F = 'gen9randombattle';
const games = Number(process.argv[2] || 50), seed0 = Number(process.argv[3] || 1);
const tally = new Map(), unsupported = new Map();
const bump = (m, k) => m.set(k, (m.get(k) || 0) + 1);
let roots = 0;

function randomChoice(req, prng) {
  if (req.forceSwitch) {
    const ok = req.side.pokemon.map((p, i) => [p, i]).filter(([p]) => !p.active && !p.condition.endsWith(' fnt'));
    return ok.length ? `switch ${ok[Math.floor(prng.random() * ok.length)][1] + 1}` : 'pass';
  }
  const a = req.active[0];
  const moves = a.moves.map((m, i) => [m, i]).filter(([m]) => !m.disabled);
  const sw = a.trapped ? [] : req.side.pokemon.map((p, i) => [p, i]).filter(([p]) => !p.active && !p.condition.endsWith(' fnt'));
  if (sw.length && prng.random() < 0.15) return `switch ${sw[Math.floor(prng.random() * sw.length)][1] + 1}`;
  if (!moves.length) return 'default';
  return `move ${moves[Math.floor(prng.random() * moves.length)][1] + 1}`;
}

function compare(tb, ib, focal, t) {
  const diff = [];
  const chk = (k, a, b) => { if (JSON.stringify(a) !== JSON.stringify(b)) { diff.push(k); if (process.env.SHOW === k) console.error(k, JSON.stringify(a), '|', JSON.stringify(b)); } };
  for (const n of [0, 1]) {
    const own = n === focal;
    const ts = tb.sides[n], is = ib.sides[n];
    for (const tp of ts.pokemon) {
      const ip = is.pokemon.find(x => x.fullname === tp.fullname);
      const seen = own || [...t.oppTeam.keys()].includes(tp.fullname);
      if (!seen) continue;
      if (!ip) { diff.push(`${own ? 'own' : 'opp'}.missing`); continue; }
      const tag = own ? 'own' : 'opp';
      chk(`${tag}.active`, tp.isActive, ip.isActive);
      chk(`${tag}.fainted`, tp.fainted, ip.fainted);
      chk(`${tag}.status`, tp.status, ip.status);
      chk(`${tag}.boosts`, Object.entries(tp.boosts).sort(), Object.entries(ip.boosts).sort());
      if (own) {
        chk('own.hp', tp.hp, ip.hp); if (!tp.fainted) chk('own.maxhp', tp.maxhp, ip.maxhp); chk('own.stats', tp.storedStats, ip.storedStats);
        chk('own.item', tp.item, ip.item); chk('own.ability', tp.ability, ip.ability);
        chk('own.pp', tp.moveSlots.map(m => [m.id, m.pp]), ip.moveSlots.map(m => [m.id, m.pp]));
      } else {
        chk('opp.hpfrac', Math.ceil(100 * tp.hp / tp.maxhp), Math.ceil(100 * ip.hp / ip.maxhp));
        if (tp.isActive && tp.volatiles.choicelock && tp.item === ip.item) chk('opp.choicelock-known-item', true, !!ip.volatiles.choicelock);
      }
      chk(`${tag}.tera`, tp.terastallized || null, ip.terastallized || null);
      if (tp.isActive) {
        chk(`${tag}.volatiles`, Object.keys(tp.volatiles).filter(k => own || k !== 'choicelock').sort(), Object.keys(ip.volatiles).sort());
        for (const [k, v] of Object.entries(tp.volatiles)) {
          const w = ip.volatiles[k];
          if (w) { chk(`${tag}.vol.${k}.duration`, v.duration, w.duration); if (v.move) chk(`${tag}.vol.${k}.move`, v.move, w.move); }
        }
        if (own) chk('own.status.time', tp.statusState.time, ip.statusState.time);
        chk(`${tag}.activeTurns`, tp.activeTurns, ip.activeTurns);
        chk(`${tag}.lastMove`, tp.lastMove && tp.lastMove.id, ip.lastMove && ip.lastMove.id);
      }
    }
    chk(`side${own ? 'own' : 'opp'}.conds`, Object.keys(ts.sideConditions).sort(), Object.keys(is.sideConditions).sort());
    for (const [k, v] of Object.entries(ts.sideConditions)) {
      const w = is.sideConditions[k];
      if (w) { chk(`side.${k}.duration`, v.duration, w.duration); chk(`side.${k}.layers`, v.layers, w.layers); }
    }
    const slot = s => Object.entries(s.slotConditions[0]).map(([k, v]) => [k, v.startingTurn, v.endingTurn, v.move, v.source.fullname, own && v.hp]).sort();
    chk(`side${own ? 'own' : 'opp'}.slots`, slot(ts), slot(is));
    if (slot(ts).length) bump(tally, 'delayed effect present');
    chk(`side${own ? 'own' : 'opp'}.left`, ts.pokemonLeft, is.pokemonLeft);
  }
  chk('weather', tb.field.weather, ib.field.weather);
  if (tb.field.weather) chk('weather.duration', tb.field.weatherState.duration, ib.field.weatherState.duration);
  chk('terrain', tb.field.terrain, ib.field.terrain);
  if (tb.field.terrain) chk('terrain.duration', tb.field.terrainState.duration, ib.field.terrainState.duration);
  chk('pseudo', Object.keys(tb.field.pseudoWeather).sort(), Object.keys(ib.field.pseudoWeather).sort());
  chk('turn', tb.turn, ib.turn);
  const tr = tb.sides[focal].activeRequest, ir = ib.sides[focal].activeRequest;
  if (!tr.active) { chk('request.switch', [tr.forceSwitch, tb.sides[1 - focal].activeRequest.forceSwitch || null], [ir.forceSwitch, ib.sides[1 - focal].activeRequest.forceSwitch || null]); return diff; }
  chk('request.moves', tr.active[0].moves.map(m => [m.id, m.pp, !!m.disabled]), ir.active[0].moves.map(m => [m.id, m.pp, !!m.disabled]));
  chk('request.trapped', !!(tr.active[0].trapped || tr.active[0].maybeTrapped), !!(ir.active[0].trapped || ir.active[0].maybeTrapped));
  chk('request.tera', tr.active[0].canTerastallize || null, ir.active[0].canTerastallize || null);
  return diff;
}

for (let g = 0; g < games; g++) {
  const prng = new PRNG([seed0, g, 1, 2]);
  const run = new TrackedBattle(F, [seed0, g, 3, 4], [Teams.generate(F, {seed: [seed0, g, 5, 6]}), Teams.generate(F, {seed: [seed0, g, 7, 8]})]);
  for (let step = 0; step < 300 && !run.sim.ended; step++) {
    const sides = run.sim.pendingSides();
    const joint = sides.length === 2 && sides.every(s => { const r = run.sim.request(s); return r.active && !r.forceSwitch && !r.wait; });
    // FAINT=1: the choice of a replacement instead of the move requests
    const fnt = sides.filter(s => run.sim.request(s).forceSwitch && run.sim.request(s).side.pokemon[0].condition.endsWith(' fnt'));
    if (process.env.FAINT ? fnt.length : joint && prng.random() < 0.3) {
      const focal = process.env.FAINT ? fnt[0] : prng.random() < 0.5 ? 0 : 1;
      roots++;
      try {
        const imp = importRun(run.streams[focal], focal, [g, step, 1, 1], new PRNG([g, step, 2, 2]), null, true);
        const d = compare(run.sim.battle, imp.sim.battle, focal, imp.trackers[focal]);
        bump(tally, d.length ? 'mismatch' : 'exact');
        for (const k of new Set(d)) bump(tally, k);
      } catch (e) {
        if (e instanceof Unsupported) bump(unsupported, e.message);
        else { bump(unsupported, 'crash: ' + String(e.message).slice(0, 80)); if (process.env.TRACE) console.error(e); }
      }
    }
    for (const s of sides) run.sim.choose(s, randomChoice(run.sim.request(s), prng));
  }
}
console.log('roots', roots);
console.log([...tally.entries()].sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${v}`).join('\n'));
console.log('-- unsupported');
console.log([...unsupported.entries()].sort((a, b) => b[1] - a[1]).map(([k, v]) => `${k} ${v}`).join('\n'));
