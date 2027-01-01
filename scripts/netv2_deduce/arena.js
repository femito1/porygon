'use strict';
// node arena.js FILE.json.gz...: how often do the rules of evidence.js speak in the bot's own recorded arena games? Nothing is fitted and no real set is known here. Reads what a client got up to each of our choices.
// At the end one check of correctness is possible: an item that the battle itself shows later must not have been ruled out before.
const fs = require('fs'), zlib = require('zlib');
const {SideTracker} = require('../../fastenv/js/tracker');
const {toID} = require('../../fastenv/js/ps');
const E = require('../../fastenv/js/encoder_v2');
const {Evidence} = require('./evidence');
E.setOwnTeraVisible(true);

const SERVER = /^\|(c|c:|chat|j|J|join|l|L|leave|n|N|name|inactive|inactiveoff|raw|html|uhtml|uhtmlchange|bigerror|init|title|deinit|expire|askreg|:|b|battle)\|/;  // lines of the server that a simulator's stream does not have
const sum = {games: 0, decisions: 0, seen: 0, active: 0, changed: 0, 'changed, active': 0, moved: 0, 'item shown later': 0, 'item shown later, ruled out before': 0, failed: 0}, why = {}, sources = {}, bad = [];
const bump = (o, k, n = 1) => { o[k] = (o[k] || 0) + n; };
let ms = 0;
for (const file of process.argv.slice(2)) {
  try {
    const log = JSON.parse(zlib.gunzipSync(fs.readFileSync(file))), text = log.map(x => x[1]).filter(x => x.startsWith('>battle')).join('\n');
    const req = JSON.parse(/^\|request\|(\{.*"side".*)$/m.exec(text)[1]), focal = Number(req.side.id[1]) - 1, username = req.side.name;
    const t = new SideTracker({format: 'gen9randombattle', side: focal, username}), x = new Evidence(focal, username), stream = [], before = new Map();
    for (const [, m] of log) {
      if (m.startsWith('ANSWER')) {
        const r = t.lastRequest;
        if (!r || !r.active || r.forceSwitch || r.wait) continue;
        const t0 = process.hrtime.bigint(); x.feed(stream); ms += Number(process.hrtime.bigint() - t0) / 1e6;
        sum.decisions++;
        for (const [key, mon] of t.oppTeam) {
          const e = E.lib(9).species.get(E.setSpecies(9, mon.species)), y = x.mons.get(key);
          if (mon.fainted || !e || !y) continue;
          const v = E.oppView(t, mon), pool = E.consistentRevealed(e.sets, v.revealed, v.ability, v.item, v.tera), w = x.weigh(key, e.sets, pool, v);
          sum.seen++; sum.active += !!mon.active; bump(why, w.why === null ? 'changed' : w.why);
          if (w.why === null) {
            sum.changed++; sum['changed, active'] += !!mon.active;
            const N = pool.reduce((a, s) => a + s.n, 0), W = w.weights.reduce((a, b) => a + b, 0), p = new Map(pool.map(s => [s, s.n / N]));
            sum.moved += w.sets.reduce((a, s, i) => a + Math.max(0, w.weights[i] / W - (p.get(s) || 0)), 0);  // share of the draws that land on another set
            for (const k of new Set(y.seen.map(z => z.source))) bump(sources, k);
          }
          if (y.known !== null) bump(sources, 'item');
        }
        for (const y of x.mons.values()) if (y.known === null && y.seen.length) before.set(y.key, y.seen.slice());
        continue;
      }
      if (!m.startsWith('>battle')) continue;
      const lines = m.split('\n').slice(1).filter(l => !SERVER.test(l));
      if (lines.length) { stream.push(lines.join('\n')); t.onLog(stream.at(-1)); }
    }
    x.feed(stream); sum.games++;
    for (const y of x.mons.values()) if (y.known !== null && !y.off && before.has(y.key)) {
      sum['item shown later']++;
      const fit = x.sets(y).filter(s => toID(s.item) === y.known);
      if (fit.length && !fit.some(s => before.get(y.key).every(z => z.ok(s)))) { sum['item shown later, ruled out before']++; bad.push([file.split('/').pop(), y.key, y.known, before.get(y.key).filter(z => !fit.some(s => z.ok(s))).map(z => `${z.source} turn ${z.turn}`)]); }
    }
  } catch (error) { sum.failed++; if (bad.length < 20) bad.push([file.split('/').pop(), String(error.message).slice(0, 150)]); }
}
console.log(JSON.stringify({...sum, moved: sum.moved / Math.max(1, sum.changed), 'ms a decision': ms / Math.max(1, sum.decisions), why, sources, bad: bad.slice(0, 20)}));
