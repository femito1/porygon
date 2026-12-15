// A battle for search that runs in pikapro but looks like TrackedBattle (netv2_early_turn/clone.js): .sim, .trackers. Copies cost microseconds, not milliseconds.
'use strict';
const path = require('path');
const {Sim} = require(process.env.PIKANODE || path.join(__dirname, 'pikanode.node'));
const {position} = require('./position');
const sim = new Sim();
const freed = new FinalizationRegistry(id => sim.drop(id));  // a battle that nobody refers to any more

// Data that is only read, or replaced as a whole: shared between copies. Everything else in a tracker is copied.
const SHARED = new Set(['G', 'C', 'e', 'lastRequest', 'baseStats', 'tempBaseStats', 'v2view', 'possibleAbilities', 'bsVal']);

/** A deep copy of a SideTracker; objects that occur twice stay one object. */
function cloneTracker(tracker) {
  const seen = new Map();
  const copy = x => {
    if (x === null || typeof x !== 'object') return x;
    let y = seen.get(x);
    if (y !== undefined) return y;
    if (x instanceof Map) {
      y = new Map(); seen.set(x, y);
      for (const [k, v] of x) y.set(k, copy(v));
    } else if (x instanceof Set) {
      y = new Set(x); seen.set(x, y);
    } else if (Array.isArray(x)) {
      y = []; seen.set(x, y);
      for (const v of x) y.push(copy(v));
    } else {
      y = Object.create(Object.getPrototypeOf(x)); seen.set(x, y);
      for (const k of Object.keys(x)) { const v = x[k]; y[k] = typeof v !== 'object' || v === null || SHARED.has(k) ? v : copy(v); }
    }
    return y;
  };
  return copy(tracker);
}

class PikaSim {
  constructor(id, trackers) { this.id = id; this.trackers = trackers; this.requests = [null, null]; this.errors = [[], []]; freed.register(this, id, this); }
  get state() { return sim.status(this.id); }
  get ended() { return (this.state & 4) !== 0; }
  get winner() { const s = this.state; return s & 8 ? 'p1' : s & 16 ? 'p2' : ''; }
  get turn() { return sim.turn(this.id); }
  pendingSides() { const s = this.state; return s & 4 ? [] : [0, 1].filter(i => s & (1 << i)); }
  request(n) { return this.requests[n] || (this.requests[n] = JSON.parse(sim.request(this.id, n))); }
  /** False if the choice is refused and has to be made again. */
  choose(n, choice) {
    const out = sim.choose(this.id, n, choice);
    let ok = true;
    for (let i = 0; i < out.length; i += 2) {
      const tag = out[i], s = tag.charCodeAt(1) - 48, t = this.trackers[s];
      if (tag[0] === 'L') { if (out[i + 1]) t.onLog(out[i + 1]); } else if (tag[0] === 'R') { const r = JSON.parse(out[i + 1]); this.requests[s] = r; t.onRequest(r); } else { this.errors[s].push(out[i + 1]); t.onError(out[i + 1]); ok = false; }
    }
    if (this.ended) this.requests = [null, null];
    return ok;
  }
  drop() { freed.unregister(this); sim.drop(this.id); }
}

/** A saved position: a Showdown battle and the two players' trackers as they stand. Throws what the simulator has no place for. */
class PikaRoot {
  constructor(battle, trackers, Teams) { this.id = sim.load(position(battle, Teams)); this.trackers = trackers; freed.register(this, this.id, this); }
  fork(seed) {
    const trackers = this.trackers.map(cloneTracker);
    const copy = new PikaSim(sim.fork(this.id, seed), trackers);
    return {sim: copy, trackers, streams: copy.errors, pika: true};  // of the streams only refusals are read later (pilot_host.js submit)
  }
  drop() { freed.unregister(this); sim.drop(this.id); }
}

module.exports = {PikaRoot, PikaSim, cloneTracker};
