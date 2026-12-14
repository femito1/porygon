'use strict';
// Self-play with uniformly sampled joint decisions saved as roots, and one-turn forks of those roots.
const assert = require('node:assert/strict');
const readline = require('node:readline');
const {TrackedBattle} = require('../netv2_early_turn/clone');
const {submit} = require('../netv2_early_turn/pilot_host');
const {Teams, PRNG} = require('../../fastenv/js/ps');
const E = require('../../fastenv/js/encoder_v2');

const FORMAT = 'gen9randombattle';
const MAX_ROUNDS = 2000;
const games = new Map();
const roots = new Map();

function view(tracker) {
  const obs = E.allocate(E.fields(9), 1);
  E.encodeFields(tracker, obs, 0);
  return Object.fromEntries(Object.entries(obs).map(([name, data]) => [name, Array.from(data)]));
}

function joint(run, sides) {
  return sides.length === 2 && sides.every(side => {
    const req = run.sim.request(side);
    return req.active && !req.forceSwitch && !req.wait && !req.teamPreview &&
      run.sim.battle.sides[side].choice.actions.length === 0;
  });
}

function observe(id, game) {
  const {sim, trackers} = game.run;
  if (sim.ended || game.rounds >= MAX_ROUNDS) {
    games.delete(id);
    return {id, turn: sim.turn, terminal: sim.ended, winner: sim.ended ? sim.winner : null};
  }
  const sides = sim.pendingSides();
  assert(sides.length > 0, 'waiting without a pending choice');
  return {id, turn: sim.turn, joint: joint(game.run, sides),
    decisions: sides.map(side => ({side, obs: view(trackers[side])}))};
}

function handle(op, {id, seed, teamSeeds, root, choices}) {
  if (op === 'save') {
    const {run} = games.get(id);
    assert(joint(run, run.sim.pendingSides()));
    roots.set(root, run.snapshot());
    return {id};
  }
  if (op === 'drop') return {id, dropped: games.delete(id)};
  if (op === 'forget') return {id, forgotten: roots.delete(root)};
  if (op === 'new') {
    const run = new TrackedBattle(FORMAT, seed, teamSeeds.map(words => Teams.generate(FORMAT, {seed: words})));
    games.set(id, {run, rounds: 0, retries: [0, 0]});
    return observe(id, games.get(id));
  }
  if (op === 'fork') {
    const run = TrackedBattle.restore(roots.get(root));
    run.sim.battle.prng = new PRNG(seed);  // resetRNG() also logs, which clears a trapped player's retry request
    games.set(id, {run, rounds: 0, retries: [0, 0]});
  }
  const game = games.get(id);
  const rejected = submit(game, choices, false);
  return {...observe(id, game), rejected};
}

async function main() {
  const input = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
  for await (const line of input) {
    const {op, ownTera, batch} = JSON.parse(line);
    let reply;
    if (op === 'hello') {
      E.setOwnTeraVisible(ownTera);
      reply = E.fields(9);
    } else if (op === 'clear') {
      roots.clear();
      reply = true;
    } else {
      reply = batch.map(message => {
        try {
          return handle(op, message);
        } catch (error) {
          games.delete(message.id);
          return {id: message.id, error: String(error)};
        }
      });
    }
    process.stdout.write(JSON.stringify(reply) + '\n');
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
