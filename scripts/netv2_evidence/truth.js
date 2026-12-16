'use strict';
// Real teams of our own recorded games, from their seeds: node truth.js < {"file": {"seed": [4 words], "side": 0 | 1}, ...} > {"file": {"p1: Name": {moves, item, ability, tera}}}
const {Teams, toID} = require('../../fastenv/js/ps');
const jobs = JSON.parse(require('node:fs').readFileSync(0, 'utf8')), out = {};
for (const [file, {seed, side}] of Object.entries(jobs)) {
  out[file] = Object.fromEntries(Teams.generate('gen9randombattle', {seed}).map(s => [`p${side + 1}: ${s.name}`, {moves: s.moves.map(toID), item: toID(s.item), ability: toID(s.ability), tera: toID(s.teraType)}]));
}
process.stdout.write(JSON.stringify(out));
