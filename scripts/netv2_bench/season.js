'use strict';
// Does the arena play with the random sets we trained on? Levels and moves of both sides' Pokemon in recorded arena games against Showdown's sets file of our checkout. node season.js STREAMS [sets.json]
const fs = require('node:fs'), path = require('node:path'), zlib = require('node:zlib');
const {PS_DIR, Dex, toID} = require('../../fastenv/js/ps');
const file = process.argv[3] || path.join(PS_DIR, 'data/random-battles/gen9/sets.json');
const sets = JSON.parse(fs.readFileSync(file, 'utf8')), dir = process.argv[2];
const n = {mons: 0, unknown: 0, level: 0, moves: 0, strange: 0}, lv = {}, mv = {}, days = {};
for (const f of fs.readdirSync(dir)) {
  const log = JSON.parse(zlib.gunzipSync(fs.readFileSync(path.join(dir, f)))), seen = new Map(), used = new Set();
  const day = new Date(log[0][0] * 1000).toISOString().slice(0, 10), d = days[day] ??= [0, 0]; d[0]++;
  for (const [, m] of log) for (const x of m.split('\n')) {
    const p = x.split('|');
    if (p[1] === 'switch') {
      const [sp, ...rest] = p[3].split(', '), l = rest.find(r => /^L\d+$/.test(r));
      seen.set(p[2].replace(/^(p\d)\w: /, '$1 '), [sp, l ? Number(l.slice(1)) : 100]);
    } else if (p[1] === 'move' && !x.includes('[from]') && !x.includes('[zeffect]')) used.add(p[2].replace(/^(p\d)\w: /, '$1 ') + '|' + toID(p[3]));
  }
  let odd = false;
  for (const [k, [sp, l]] of seen) {
    n.mons++;
    const s = Dex.species.get(sp), e = sets[s.id] || sets[toID(s.battleOnly || '')] || sets[toID(s.changesFrom || '')] || sets[toID(s.baseSpecies)];
    if (!e) { n.unknown++; continue; }
    if (e.level !== l) { n.level++; odd = true; (lv[`${sp} ours ${e.level} arena ${l}`] ??= [0])[0]++; }
    const pool = new Set(e.sets.flatMap(r => r.movepool.map(toID)));
    for (const u of used) if (u.startsWith(k + '|')) { const m = u.split('|')[1]; n.moves++; if (!pool.has(m) && m !== 'struggle') { n.strange++; (mv[`${sp}: ${m}`] ??= [0])[0]++; } }
  }
  d[1] += odd;
}
const top = o => Object.entries(o).sort((a, b) => b[1][0] - a[1][0]).slice(0, 25).map(([k, v]) => `${k} x${v[0]}`).join('; ');
console.log(n, '\ngames per day [all, with another level]:', JSON.stringify(days), `\nlevels (${Object.keys(lv).length} kinds):`, top(lv), `\nmoves outside our pool (${Object.keys(mv).length} kinds):`, top(mv));
