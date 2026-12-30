'use strict';
// A copy of a running battle with both sides' trackers, in memory: every object of the battle is copied once, what the simulator itself has frozen (moves, species, items, conditions) and its dex and rules stay shared. About ten times as fast as the simulator's own way through JSON plus replaying the trackers' messages (netv2_early_turn/clone.js), with the same dice.
const path = require('node:path');
const FE = path.join(__dirname, '../../../fastenv/js');
const {Dex} = require(path.join(FE, 'ps'));
const {SimBattle} = require(path.join(FE, 'battle'));
const SHARED = new Set([Dex.constructor, Dex.formats.getRuleTable(Dex.formats.get('gen9randombattle')).constructor]);

function deep(x, seen) {
  if (x === null || typeof x !== 'object') return x;
  const had = seen.get(x);
  if (had !== undefined) return had;
  if (Object.isFrozen(x) || SHARED.has(x.constructor)) return x;
  if (Array.isArray(x)) {
    const out = new Array(x.length); seen.set(x, out);
    for (let i = 0; i < x.length; i++) out[i] = deep(x[i], seen);
    return out;
  }
  if (x instanceof Map) { const out = new Map(); seen.set(x, out); for (const [k, v] of x) out.set(deep(k, seen), deep(v, seen)); return out; }
  if (x instanceof Set) { const out = new Set(); seen.set(x, out); for (const v of x) out.add(deep(v, seen)); return out; }
  if (ArrayBuffer.isView(x)) return x.slice();
  const out = Object.create(Object.getPrototypeOf(x)); seen.set(x, out);
  for (const k of Object.keys(x)) out[k] = deep(x[k], seen);
  return out;
}

// Two functions of every Pokemon are arrow functions made in its constructor and stay tied to the original. The same source, made again inside a function called on the copy, is tied to the copy.
const MADE = new Map();
function tie(owner, name) {
  const source = owner[name].toString();
  if (!MADE.has(source)) MADE.set(source, new Function(`return ${source};`));
  owner[name] = MADE.get(source).call(owner);
}

const FROZEN = new Set();
/** The trackers' tables (poke-env's static data) never change after loading: frozen once, they stay shared. */
function freeze(x) {
  if (x === null || typeof x !== 'object' || Object.isFrozen(x) || ArrayBuffer.isView(x)) return;
  Object.freeze(x);
  for (const v of x instanceof Map ? x.values() : x instanceof Set ? [] : Object.values(x)) freeze(v);
}

/** {sim, trackers}: `sim` a SimBattle whose messages go to the copied trackers only. */
function copy(sim, trackers) {
  for (const t of trackers) for (const table of [t.G, t.C]) if (!FROZEN.has(table)) { FROZEN.add(table); freeze(table); }
  const seen = new Map();
  const t2 = trackers.map(t => deep(t, seen));
  const out = Object.create(SimBattle.prototype);
  Object.assign(out, {format: sim.format, teams: sim.teams, keepRequestJSON: false,
    onLog: (n, text) => t2[n].onLog(text), onRequest: (n, req) => t2[n].onRequest(req), onError: (n, text) => t2[n].onError(text)});
  out.battle = deep(sim.battle, seen);
  out.battle.send = (type, data) => out._send(type, data);
  for (const side of out.battle.sides) {
    for (const p of side.pokemon) { tie(p, 'getHealth'); tie(p, 'getFullDetails'); }
    side.emitRequest = function (update = this.activeRequest, updated = false) {
      if (updated) update.update = true;
      this.activeRequest = update;
      out.onRequest(this.n, update, null);
    };
  }
  return {sim: out, trackers: t2};
}
module.exports = {copy, deep};
