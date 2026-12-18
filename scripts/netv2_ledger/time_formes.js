// Positions for time_formes.py: one JSON line {kind, stream, focal, turn, active} per position of random games. kind `forme`: one of ONLY is active; `plain`: none is in either team.
//   ONLY=Cramorant,Minior node time_formes.js POSITIONS_OF_EACH_KIND SEED > positions.jsonl
'use strict';
const path = require('path');
const root = path.join(__dirname, '../..');
const {TrackedBattle} = require(path.join(root, 'scripts/netv2_early_turn/clone'));
const {Teams, PRNG} = require(path.join(root, 'fastenv/js/ps'));
const E = require(path.join(root, 'fastenv/js/encoder_v2'));
E.setOwnTeraVisible(true);
const [want, seed] = [Number(process.argv[2]), Number(process.argv[3])], ONLY = process.env.ONLY.split(','), F = 'gen9randombattle';
const named = p => ONLY.some(x => (p.species.name || p.species).startsWith(x));
const legal = t => { const m = new Uint8Array(E.nActions(9)); E.actionMask(t, m); return Array.from(m.keys()).filter(a => m[a]); };
const have = {forme: 0, plain: 0};
for (let g = 0; have.forme < want || have.plain < want; g++) {
  const kind = have.forme < want ? 'forme' : 'plain', prng = new PRNG([seed, g, 1, 2]);
  const teams = [0, 1].map(k => { for (let n = 0; ; n++) { const t = Teams.generate(F, {seed: [seed, g, 5 + k, 6 + n]}); if (kind === 'plain' ? !t.some(named) : k || t.some(named)) return t; } });
  const run = new TrackedBattle(F, [seed, g, 3, 4], teams);
  let taken = 0;  // at most two positions of a game
  for (let n = 0; n < 400 && !run.sim.ended && taken < 2 && have[kind] < want; n++) {
    const sides = run.sim.pendingSides(), active = run.sim.battle.sides.map(s => s.active[0]);
    if (sides.length === 2 && run.sim.request(0).active && (kind === 'plain' || active.some(named)) && prng.random() < 0.2) {
      const focal = prng.random() < 0.5 ? 0 : 1;
      process.stdout.write(JSON.stringify({kind, stream: run.streams[focal], focal, turn: run.sim.battle.turn, active: active.map(p => p.species.name)}) + '\n');
      taken++; have[kind]++;
    }
    const s = sides[0], menu = legal(run.trackers[s]);
    run.sim.choose(s, E.actionToChoice(run.trackers[s], menu[Math.floor(prng.random() * menu.length)]));
  }
}
