'use strict';
// Teams for one fastenv worker with a single battle slot.
// The host builds its PRNG as [seed & 0xffff, seed >>> 16, 0x5eed, 0xfa57]
// and each new battle draws three 4-word seeds: team 0, team 1, battle.
// With one slot those draws are not interleaved with another slot.
// stdin lines are "<workerSeed> <k>". stdout is one JSON line [[6x8],[6x8]].
const fs = require('fs');
const path = require('path');
const readline = require('readline');

const js = process.env.K4_JS;
if (!js) throw new Error('K4_JS is unset');
const {PRNG} = require(path.join(js, 'ps.js'));
const {Teams} = require(path.join(js, 'battle.js'));
const aux = require(path.join(js, 'aux.js'));
const format = process.env.K4_FORMAT || 'gen9randombattle';
const gen = 9;

function pack(team) {
  return aux.teamIds(team, gen).map((m) => Array.from(m.ids));
}

function emit(obj) {
  fs.writeSync(1, JSON.stringify(obj) + '\n');
}

// One cursor per worker seed. Advancing it one battle is the same draws as
// replaying from the start through k, and a request behind the cursor replays.
const cursor = new Map();

function teamsFor(workerSeed, k) {
  const key = String(workerSeed >>> 0);
  let st = cursor.get(key);
  if (!st || st.next > k) {
    const u = workerSeed >>> 0;
    st = {next: 0, prng: new PRNG([u & 0xffff, (u >>> 16) & 0xffff, 0x5eed, 0xfa57])};
  }
  const draw = () => [0, 1, 2, 3].map(() => st.prng.random(0x10000));
  let made;
  while (st.next <= k) {
    const t0 = Teams.generate(format, {seed: draw()});
    const t1 = Teams.generate(format, {seed: draw()});
    draw();
    made = [pack(t0), pack(t1)];
    st.next += 1;
  }
  cursor.set(key, st);
  return made;
}

if (process.argv[2] === '--from-dump') {
  const lines = fs.readFileSync(process.argv[3], 'utf8').split('\n').filter(Boolean);
  const games = lines.map((s) => JSON.parse(s)).filter((x) => x.t === 'G');
  if (games.length < 1) {
    process.stderr.write('no finished game\n');
    process.exit(1);
  }
  for (const g of games) emit([pack(g.teams[0]), pack(g.teams[1])]);
  process.exit(0);
}

const rl = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
rl.on('line', (line) => {
  const parts = line.trim().split(/\s+/);
  if (parts.length !== 2) {
    process.stderr.write('bad team request\n');
    process.exit(1);
  }
  const seed = Number(parts[0]);
  const k = Number(parts[1]);
  if (!Number.isInteger(k) || k < 0 || !Number.isFinite(seed)) {
    process.stderr.write('bad team request\n');
    process.exit(1);
  }
  emit(teamsFor(seed, k));
});
