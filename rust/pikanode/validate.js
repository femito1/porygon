// Does a position loaded into pikapro play on exactly as in Showdown? Random games; at sampled worlds (host.js op `world`) or, with TRUE=1, at the true battle of the game,
// the same random choices with the same random numbers are played to the end in both, through the code the search uses (TrackedBattle and pika.js). At every step the messages
// and requests of both players, who has to choose, the network inputs, and at the end the winner must be equal.   node validate.js REPO GAMES SEED
'use strict';
const path = require('path');
const [repo, games, seed0] = [path.resolve(process.argv[2]), Number(process.argv[3] || 20), Number(process.argv[4] || 1)];
const {TrackedBattle} = require(path.join(repo, 'scripts/netv2_early_turn/clone'));
const {Teams, PRNG} = require(path.join(repo, 'fastenv/js/ps'));
const E = require(path.join(repo, 'fastenv/js/encoder_v2'));
const host = require(path.join(repo, 'scripts/netv2_ledger/host'));
const {PikaRoot} = require('./pika');
const F = 'gen9randombattle', TRUE = !!process.env.TRUE;
E.setOwnTeraVisible(true);
const tally = new Map(), shown = new Map(), bump = k => tally.set(k, (tally.get(k) || 0) + 1);
const legal = t => { const m = new Uint8Array(E.nActions(9)); E.actionMask(t, m); return Array.from(m.keys()).filter(a => m[a]); };
const view = t => { const obs = E.allocate(E.fields(9), 1); E.encodeFields(t, obs, 0); return Buffer.concat(E.fields(9).map(([n]) => Buffer.from(obs[n].buffer, obs[n].byteOffset, obs[n].byteLength))); };
// hints are left out: Showdown prints some only once per battle, and a loaded position does not know which were printed
const clean = s => s.split('\n').filter(l => l && !l.startsWith('|t:|') && !l.startsWith('|debug|') && !l.startsWith('|-hint|') && l !== '|' && !/^\|detailschange\|.*\[silent\]$/.test(l)).join('\n');
let steps = 0, tPS = 0, tRS = 0;
const now = () => Number(process.hrtime.bigint()) / 1e3;

/** Record what both trackers of a battle are told. */
function tap(trackers) {
  const sent = [];
  trackers.forEach((t, s) => {
    for (const [tag, name] of [['L', 'onLog'], ['R', 'onRequest'], ['E', 'onError']]) {
      const inner = t[name].bind(t);
      t[name] = x => { sent.push([tag + s, tag === 'R' ? JSON.stringify(x) : clean(x)]); return inner(x); };
    }
  });
  return sent;
}

function differ(a, b, x, y) {  // messages of one step, then the state of both battles
  for (let i = 0; i < Math.max(x.length, y.length); i++) {
    if (!x[i] || !y[i] || x[i][0] !== y[i][0]) return ['messages', JSON.stringify(x[i]), JSON.stringify(y[i])];
    if (x[i][1] !== y[i][1]) {
      const p = x[i][1].split('\n'), q = y[i][1].split('\n'), k = p.findIndex((l, j) => l !== q[j]);
      return [x[i][0][0] === 'R' ? 'request' : 'line ' + String(p[k]).split('|')[1], (p[k - 1] || '') + '  ' + p[k], (q[k - 1] || '') + '  ' + q[k]];
    }
  }
  if (a.sim.ended !== b.sim.ended) return ['ended', a.sim.ended, b.sim.ended];
  if (a.sim.ended) return String(a.sim.winner || '') === b.sim.winner ? null : ['winner', a.sim.winner, b.sim.winner];
  const [s, u] = [a.sim.pendingSides(), b.sim.pendingSides()];
  if (String(s) !== String(u)) return ['who chooses', s, u];
  for (const n of s) if (!view(a.trackers[n]).equals(view(b.trackers[n]))) return ['network input', '', ''];
  return null;
}

/** A generated team; with ONLY=Cramorant,Minior one that holds at least one of these (the next such team of the generator). */
function team(g, k) {
  for (let n = 0; ; n++) {
    const t = Teams.generate(F, {seed: [seed0, g, k, 6 + n]});
    if (!process.env.ONLY || t.some(p => process.env.ONLY.split(',').some(x => p.species.startsWith(x)))) return t;
  }
}

for (let g = 0; g < games; g++) {
  const prng = new PRNG([seed0, g, 1, 2]);
  const run = new TrackedBattle(F, [seed0, g, 3, 4], [0, 1].map(k => team(g, 5 + k)));
  const game = {run, rounds: 0, retries: [0, 0]};
  for (let n = 0; n < 400 && !run.sim.ended; n++) {
    const sides = run.sim.pendingSides();
    const focal = sides[Math.floor(prng.random() * sides.length)], req = run.sim.request(focal);
    const ok = req.active ? sides.length === 2 : !TRUE && req.forceSwitch && req.side.pokemon[0].condition.endsWith(' fnt');
    if (ok && prng.random() < 0.15) {
      let snap = null;
      if (TRUE) snap = run.snapshot();
      else {
        host.roots.set('r', {kind: 'import', stream: run.streams[focal].slice(), focal});
        try {
          const w = host.handle('world', {id: 'w', root: 'r', seed: [g, n, 2, 2], worldSeed: [g, n, 1, 1]});
          if (w.sampled) snap = host.roots.get('w'); else bump('no world: ' + w.reason);
        } catch (e) { bump('no world: ' + String(e.message).slice(0, 80)); }
      }
      if (snap) {
        bump('worlds');
        const a = TrackedBattle.restore(snap);
        let b = null;
        try { b = new PikaRoot(a.sim.battle, a.trackers, Teams).fork([g, n, 9, 9]); } catch (e) { bump('played in Showdown: ' + String(e.message).slice(0, 80)); }
        if (b) {
          a.sim.battle.prng = new PRNG([g, n, 9, 9]);
          let bad = null, m = 0;
          for (const s of [0, 1]) { const x = JSON.stringify(a.sim.request(s)), y = JSON.stringify(b.sim.request(s)); if (x !== y) bad = bad || ['first request', x, y]; }
          const sent = tap(a.trackers), got = tap(b.trackers);
          bad = bad || differ(a, b, [], []);
          for (; m < 4000 && !a.sim.ended && !bad; m++) {
            const s = a.sim.pendingSides()[0], menu = legal(a.trackers[s]), choice = E.actionToChoice(a.trackers[s], menu[Math.floor(prng.random() * menu.length)]);
            sent.length = got.length = 0;
            const t = now(), x = a.sim.choose(s, choice), u = now(), y = b.sim.choose(s, choice);
            tRS += now() - u; tPS += u - t; steps++;
            if (!!x !== y) bad = ['choice accepted', x, y];
            bad = bad || differ(a, b, sent.filter(p => p[1]), got.filter(p => p[1]));
          }
          if (bad) {
            bump('DIFFERS: ' + bad[0]);
            if ((shown.get(bad[0]) || 0) < Number(process.env.SHOW || 1)) { shown.set(bad[0], (shown.get(bad[0]) || 0) + 1); console.log([...bad, `game ${g} turn ${a.sim.turn}, choice ${m} after the load; active ${a.sim.battle.sides.map(x => x.active[0].name + '/' + x.active[0].ability + '/' + x.active[0].item)}`].map(x => String(x).slice(0, 900)).join('\n    ')); }
          } else bump(a.sim.ended ? 'identical to the end, same winner' : 'NOT FINISHED');
        }
      }
    }
    host.submit(game, sides.map(side => { const l = legal(run.trackers[side]); return {side, action: l[Math.floor(prng.random() * l.length)]}; }), false);
  }
}
console.log((TRUE ? 'true battles ' : 'sampled worlds ') + JSON.stringify(Object.fromEntries([...tally].sort((a, b) => b[1] - a[1])), null, 1));
console.log(`per choice, with the trackers: Showdown ${(tPS / steps).toFixed(0)} us, pikapro ${(tRS / steps).toFixed(0)} us (${steps} choices)`);
