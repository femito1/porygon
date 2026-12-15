// Does a position loaded into pikapro play on exactly as in Showdown? Random games; at sampled worlds (host.js op `world`) load the position, then play the same random
// choices with the same random numbers in both, and compare every line and request each player is sent.   node validate.js REPO GAMES SEED
'use strict';
const path = require('path');
const [repo, games, seed0] = [path.resolve(process.argv[2]), Number(process.argv[3] || 20), Number(process.argv[4] || 1)];
const {TrackedBattle} = require(path.join(repo, 'scripts/netv2_early_turn/clone'));
const {Teams, PRNG} = require(path.join(repo, 'fastenv/js/ps'));
const E = require(path.join(repo, 'fastenv/js/encoder_v2'));
const host = require(path.join(repo, 'scripts/netv2_ledger/host'));
const {position} = require('./position');
const {Sim} = require('./pikanode.node');
const F = 'gen9randombattle', sim = new Sim();
E.setOwnTeraVisible(true);
const tally = new Map(), shown = new Map(), bump = k => tally.set(k, (tally.get(k) || 0) + 1);
const legal = t => { const m = new Uint8Array(E.nActions(9)); E.actionMask(t, m); return Array.from(m.keys()).filter(a => m[a]); };
const clean = s => s.split('\n').filter(l => l && !l.startsWith('|t:|') && !l.startsWith('|debug|') && l !== '|').join('\n');
let steps = 0, tPS = 0, tRS = 0, tLoad = 0, tFork = 0;
const now = () => Number(process.hrtime.bigint()) / 1e3;
for (let g = 0; g < games; g++) {
  const prng = new PRNG([seed0, g, 1, 2]);
  const run = new TrackedBattle(F, [seed0, g, 3, 4], [0, 1].map(k => Teams.generate(F, {seed: [seed0, g, 5 + k, 6]})));
  const game = {run, rounds: 0, retries: [0, 0]};
  for (let n = 0; n < 400 && !run.sim.ended; n++) {
    const sides = run.sim.pendingSides();
    const focal = sides[Math.floor(prng.random() * sides.length)], req = run.sim.request(focal);
    const ok = req.active ? sides.length === 2 : req.forceSwitch && req.side.pokemon[0].condition.endsWith(' fnt');
    if (ok && prng.random() < 0.15) {
      host.roots.set('r', {kind: 'import', stream: run.streams[focal].slice(), focal});
      let w; try { w = host.handle('world', {id: 'w', root: 'r', seed: [g, n, 2, 2], worldSeed: [g, n, 1, 1]}); } catch (e) { bump('no world'); }
      if (w && w.sampled) {
        bump('worlds');
        const a = TrackedBattle.restore(host.roots.get('w'));
        let id = null;
        try { const t = now(); const base = sim.load(position(a.sim.battle, Teams)); tLoad += now() - t; const u = now(); id = sim.fork(base, [g, n, 9, 9]); tFork += now() - u; sim.drop(base); }
        catch (e) { bump('not loaded: ' + String(e.message).slice(0, 80)); }
        if (id !== null) {
          a.sim.battle.prng = new PRNG([g, n, 9, 9]);
          const sent = [];  // what Showdown sends
          for (const s of [0, 1]) a.trackers[s].tap = null;
          const on = {onLog: a.sim.onLog, onRequest: a.sim.onRequest, onError: a.sim.onError};
          a.sim.onLog = (s, x) => { sent.push(['L' + s, clean(x)]); on.onLog(s, x); };
          a.sim.onRequest = (s, r, j) => { sent.push(['R' + s, j]); on.onRequest(s, r, j); };
          a.sim.onError = (s, x) => { sent.push(['E' + s, x]); on.onError(s, x); };
          let bad = null;
          for (const s of [0, 1]) { const x = JSON.stringify(a.sim.request(s)), y = sim.request(id, s); if (x !== y) bad = bad || ['first request', x, y]; }
          for (let m = 0; m < 1500 && !a.sim.ended && !bad; m++) {
            const s = a.sim.pendingSides()[0], menu = legal(a.trackers[s]), choice = E.actionToChoice(a.trackers[s], menu[Math.floor(prng.random() * menu.length)]);
            sent.length = 0;
            const t = now(); a.sim.choose(s, choice); const u = now();
            const got = sim.choose(id, s, choice); tRS += now() - u; tPS += u - t; steps++;
            const pairs = []; for (let i = 0; i < got.length; i += 2) pairs.push([got[i], got[i][0] === 'L' ? clean(got[i + 1]) : got[i + 1]]);
            const x = sent.filter(p => p[1]), y = pairs.filter(p => p[1]);
            for (let i = 0; i < Math.max(x.length, y.length) && !bad; i++) {
              if (!x[i] || !y[i] || x[i][0] !== y[i][0]) { bad = ['messages', JSON.stringify(x[i]), JSON.stringify(y[i])]; break; }
              if (x[i][1] !== y[i][1]) {
                const p = x[i][1].split('\n'), q = y[i][1].split('\n'), k = p.findIndex((l, j) => l !== q[j]);
                bad = [x[i][0][0] === 'R' ? 'request' : 'line ' + String(p[k]).split('|')[1], (p[k - 1] || '') + '  ' + p[k], (q[k - 1] || '') + '  ' + q[k]];
              }
            }
            if (bad) bad.push(`turn ${a.sim.turn} step ${m}`);
          }
          if (bad) { bump('DIFFERS: ' + bad[0]); if ((shown.get(bad[0]) || 0) < Number(process.env.SHOW || 1)) { shown.set(bad[0], (shown.get(bad[0]) || 0) + 1); console.log(bad.map(x => String(x).slice(0, 900)).join('\n    ')); } } else bump('identical to the end');
          sim.drop(id);
        }
      }
    }
    host.submit(game, sides.map(side => { const l = legal(run.trackers[side]); return {side, action: l[Math.floor(prng.random() * l.length)]}; }), false);
  }
}
console.log(Object.fromEntries([...tally].sort((a, b) => b[1] - a[1])));
console.log(`per choice: Showdown ${(tPS / steps).toFixed(0)} us, pikapro ${(tRS / steps).toFixed(0)} us (${steps} choices); load ${(tLoad / (tally.get('worlds') || 1)).toFixed(0)} us, fork ${(tFork / (tally.get('worlds') || 1)).toFixed(0)} us`);
