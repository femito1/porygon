'use strict';
// node copy_check.js [BATTLES] [SEED]: copies battles at every decision, plays copy and original with the same choices, and compares everything a player sees (both encoders' rows, masks) and the simulator's whole state for up to two more turns; the originals must end exactly as battles that were never copied. Prints the times of both ways to copy.
const path = require('node:path');
const FE = path.join(__dirname, '../../../fastenv/js');
const {Battle, PRNG, Teams, State} = {...require(path.join(FE, 'ps')), State: require(path.join(require(path.join(FE, 'ps')).PS_DIR, 'dist/sim/state')).State};
const {SimBattle} = require(path.join(FE, 'battle'));
const {SideTracker} = require(path.join(FE, 'tracker'));
const E = require(path.join(FE, 'encoder_v2'));
const {copy} = require('./copy');
const F = E.fields(9), FMT = 'gen9randombattle', N = +(process.argv[2] || 20), SEED = +(process.argv[3] || 1);
const TY = {f32: Float32Array, i16: Int16Array, u8: Uint8Array};
const start = (seed, teams) => {
  const trackers = [0, 1].map(side => new SideTracker({format: FMT, side}));
  const sim = new SimBattle(FMT, seed, JSON.parse(JSON.stringify(teams)), {keepRequestJSON: false, onLog: (n, t) => trackers[n].onLog(t), onRequest: (n, r) => trackers[n].onRequest(r), onError: (n, t) => trackers[n].onError(t)});
  sim.start(); return {sim, trackers};
};
const mask = t => { const m = new Uint8Array(E.nActions(9)); E.actionMask(t, m); return m; };
const sees = g => g.trackers.map(t => {
  if (!t.decisionPending) return null;
  const o = Object.fromEntries(F.map(([k, d, sh]) => [k, new TY[d](sh.reduce((a, b) => a * b, 1))]));
  E.encodeFields(t, o, 0); return JSON.stringify([Object.values(o).map(a => Array.from(a)), Array.from(mask(t))]);
});
const state = g => JSON.stringify(State.serializeBattle(g.sim.battle)).replace(/\|t:\|\d+/g, '');  // without the clock's time in the log
const play = (g, acts) => {
  const cs = acts.map((a, n) => a === null || !g.trackers[n].decisionPending ? null : E.actionToChoice(g.trackers[n], a));
  cs.forEach((c, n) => { if (c !== null) { g.trackers[n].markChosen(); if (!g.sim.choose(n, c) && !g.trackers[n].decisionPending && !g.sim.ended && g.sim.pendingSides().includes(n)) g.sim.choose(n, 'default'); } });
};
const draw = (g, rng) => g.trackers.map(t => { if (!t.decisionPending) return null; const ok = [...mask(t).keys()].filter(a => mask(t)[a]); return ok.length ? ok[rng.random(ok.length)] : null; });
const now = () => Number(process.hrtime.bigint()) / 1e6;
const first = (s0, s1, a, b, battle, turn) => {  // where the first difference is
  console.log('differs in battle', battle, 'decision', turn, 'seen the same:', JSON.stringify(s0) === JSON.stringify(s1)); let shown = 0;
  const walk = (x, y, p) => { if (shown > 5 || x === y) return; if (x === null || y === null || typeof x !== 'object' || typeof y !== 'object') { shown++; console.log(' ', p, String(JSON.stringify(x)).slice(0, 90), '|', String(JSON.stringify(y)).slice(0, 90)); return; } for (const k of new Set([...Object.keys(x), ...Object.keys(y)])) walk(x[k], y[k], `${p}.${k}`); };
  walk(a, b, 'battle');
};
let copies = 0, bad = 0, fast = 0, slow = 0, slows = 0, ends = 0; const t0 = now();
for (let b = 0; b < N; b++) {
  const rng = new PRNG([SEED, b, 3, 4]), seed = [b + 1, SEED, 5, 6], teams = [0, 1].map(i => Teams.generate(FMT, {seed: [b, i, SEED, 9]}));
  const g = start(seed, teams), plain = start(seed, teams); let live = [];  // live: copies that follow the original
  for (let turn = 0; turn < 300 && !g.sim.ended; turn++) {
    const a0 = now(), c = copy(g.sim, g.trackers); fast += now() - a0; copies++;
    if (copies % 20 === 1) { const s0 = now(); Battle.fromJSON(JSON.stringify(g.sim.battle)); slow += now() - s0; slows++; }
    live.push({g: c, left: 2});
    const acts = draw(g, rng);
    // another copy goes its own way first: it must change neither the original nor the others
    const away = copy(g.sim, g.trackers); play(away, draw(away, new PRNG([b, turn, 1, 1]))); play(away, draw(away, new PRNG([b, turn, 1, 2])));
    play(g, acts); play(plain, acts);
    const want = [JSON.stringify(sees(g)), state(g)];
    for (const x of live) { play(x.g, acts); x.left--; if (JSON.stringify(sees(x.g)) !== want[0] || state(x.g) !== want[1]) { if (!bad) first(JSON.parse(want[0]), sees(x.g), JSON.parse(want[1]), JSON.parse(state(x.g)), b, turn); bad++; } }
    live = live.filter(x => x.left > 0);
  }
  ends += g.sim.battle.log.join('\n').replace(/\|t:\|\d+/g, '') === plain.sim.battle.log.join('\n').replace(/\|t:\|\d+/g, '') ? 1 : 0;
}
console.log(JSON.stringify({battles: N, copies, differ: bad, same_end_as_uncopied: ends, copy_ms: +(fast / copies).toFixed(3), simulator_json_ms: +(slow / slows).toFixed(3), seconds: +((now() - t0) / 1000).toFixed(1)}));
process.exitCode = bad || ends !== N ? 1 : 0;
