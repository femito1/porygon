'use strict';
// Private simulator state and client prefixes stay in this process.
const assert = require('node:assert/strict');
const readline = require('node:readline');
const {TrackedBattle} = require('./clone');
const {Teams} = require('../../fastenv/js/ps');
const E = require('../../fastenv/js/encoder_v2');

const FORMAT = 'gen9randombattle';
const TURNS = new Set([5, 10, 15]);
const MAX_ROUNDS = 2000;
const games = new Map();
const roots = new Map();
let lookahead = false;
let captureTurns = TURNS;
let forcedSwitchOnly = false;
let earlyJointRoots = false;

function view(tracker) {
  const obs = E.allocate(E.fields(9), 1);
  E.encodeFields(tracker, obs, 0);
  return Object.fromEntries(Object.entries(obs).map(([name, data]) => [name, Array.from(data)]));
}

function searchView(run) {
  const tracker = run.trackers[0];
  const mask = new Uint8Array(E.nActions(9));
  E.actionMask(tracker, mask);
  return {stream: run.streams[0], choices: Array.from(mask.keys())
    .filter(action => mask[action]).map(action => [action, E.actionToChoice(tracker, action)])};
}

function jointRequest(run, sides) {
  return sides.length === 2 && sides.every(side => {
    const req = run.sim.request(side);
    return req.active && !req.forceSwitch && !req.wait && !req.teamPreview &&
      run.sim.battle.sides[side].choice.actions.length === 0;
  });
}

function rootEvents(game) {
  const events = [];
  for (const chunk of game.run.streams[0].slice(game.rootLogStart)) {
    for (const line of chunk.split('\n')) {
      if (line.startsWith('|turn|')) return events;
      if (/^\|(move|cant|-damage|faint)\|/.test(line)) events.push(line);
    }
  }
  return events;
}

function focalTeraTurn(game) {
  let turn = game.rootTurn;
  for (const chunk of game.run.streams[0].slice(game.rootLogStart)) {
    for (const line of chunk.split('\n')) {
      if (line.startsWith('|turn|')) turn = Number(line.slice(6));
      if (line.startsWith('|-terastallize|p1a: ')) return turn;
    }
  }
  return null;
}

function observe(id, game) {
  const {run} = game;
  const {sim} = run;
  if (sim.ended || game.rounds >= MAX_ROUNDS) {
    games.delete(id);
    return {id, turn: sim.turn, terminal: sim.ended, truncated: !sim.ended, winner: sim.ended ? sim.winner : null,
      ...(game.rootLogStart !== undefined && {root_events: rootEvents(game), focal_tera_turn: focalTeraTurn(game)}),
      ...(game.entry && {replacement_status: game.entry.status === 'pending'
        ? 'terminal_before_replacement' : game.entry.status})};
  }
  const sides = sim.pendingSides();
  assert(sides.length > 0, 'waiting without a pending choice');
  let root = null;
  if (game.original && forcedSwitchOnly && !game.captured && sim.turn >= 1 && sim.turn <= 15 &&
      sides.length === 1 && sides[0] === 0 && sim.request(0).forceSwitch?.[0] &&
      sim.battle.sides[0].active[0]?.fainted) {
    root = id + ':' + sim.turn;
    roots.set(root, run.snapshot());
    game.captured = true;
  }
  if (game.original && !forcedSwitchOnly && jointRequest(run, sides)) {
    const key = id + ':' + sim.turn;
    if (earlyJointRoots) {
      if (!game.captured && sim.turn >= 1 && sim.turn <= 15) root = key;
    } else if (captureTurns.has(sim.turn) && !roots.has(key)) {
      roots.set(key, run.snapshot());
      root = key;
    }
  }
  const result = {id, turn: sim.turn, root, decisions: sides.map(side => ({side, obs: view(run.trackers[side])}))};
  if (root && lookahead) result.search = searchView(run);
  return result;
}

function submit(game, choices, forced) {
  const {run} = game;
  const sides = run.sim.pendingSides();
  assert.deepEqual(choices.map(choice => choice.side), sides);
  const entry = game.entry;
  if (entry?.status === 'pending' && !forced) {
    const side = run.sim.battle.sides[0];
    if (run.sim.turn > entry.turn || side.active[0] !== entry.active) {
      entry.status = 'no_faint';
    } else if (sides.includes(0) && side.active[0].fainted && run.sim.request(0).forceSwitch?.[0]) {
      const tracker = run.trackers[0];
      const mask = new Uint8Array(E.nActions(9));
      E.actionMask(tracker, mask);
      const slot = Array.from(tracker.team.keys()).indexOf(entry.target);
      if (slot >= 0 && slot < 6 && mask[slot]) {
        choices = choices.map(choice => choice.side === 0 ? {side: 0, action: slot} : choice);
        entry.status = 'submitted';
      } else {
        entry.status = 'unavailable';
      }
    }
  }
  // Convert both actions before either is submitted.
  const commands = choices.map(({side, action}) => {
    const mask = new Uint8Array(E.nActions(9));
    E.actionMask(run.trackers[side], mask);
    assert(Number.isInteger(action) && mask[action], 'action outside own-side mask');
    const command = E.actionToChoice(run.trackers[side], action);
    assert.notEqual(command, 'default', 'masked action fell back to default');
    return command;
  });
  const rejected = [];
  sides.forEach((side, index) => {
    const tracker = run.trackers[side];
    const before = run.streams[side].length;
    const command = commands[index];
    const action = choices[index].action;
    const target = action < 6 ? Array.from(tracker.team.keys())[action] : null;
    // A transformed active can shadow a bench Pokémon's name in Showdown's name lookup.
    const slot = target === null ? -1 : tracker.lastRequest.side.pokemon
      .findIndex(mon => mon.ident === target && !mon.active);
    tracker.markChosen();
    let accepted = run.sim.choose(side, command);
    if (!accepted && slot >= 0 && run.streams[side].slice(before).includes(
      "|error|[Invalid choice] Can't switch: You can't switch to an active Pokémon"
    )) {
      tracker.markChosen();
      accepted = run.sim.choose(side, `switch ${slot + 1}`);
    }
    if (!accepted) {
      rejected.push(side);
      if (forced) {
        const error = run.streams[side].slice(before).find(message => message.startsWith('|error|'));
        const trapped = commands[index].startsWith('switch ') && tracker.trapped &&
          run.sim.request(side)?.active?.some(active => active.trapped) &&
          run.sim.pendingSides().includes(side) &&
          error === "|error|[Unavailable choice] Can't switch: The active Pokémon is trapped";
        if (!trapped) throw new Error(`simulator rejected forced root action for side ${side}: ${error}`);
      } else {
        assert(tracker.decisionPending, 'rejection without a replacement decision');
      }
      // After a trap confirmation, the policy sees the corrected request. A valid
      // choice already submitted by the other side stays fixed in Showdown.
      assert(++game.retries[side] <= 3, 'repeated policy rejection');
    } else {
      game.retries[side] = 0;
    }
  });
  game.rounds++;
  if (entry?.status === 'submitted') {
    entry.status = rejected.includes(0) ? 'rejected' : 'used';
  }
  return rejected;
}

function dispatch({op, ownTera, batch, searchProposals, turn5Only, openingModal, forcedSwitch, earlyJoint, captureRoots, gameId, actions, seeds}) {
  if (op === 'hello') {
    lookahead = searchProposals === true;
    forcedSwitchOnly = forcedSwitch === true;
    earlyJointRoots = earlyJoint === true;
    captureTurns = captureRoots === false ? new Set()
      : openingModal ? new Set([1]) : lookahead || turn5Only === true ? new Set([5]) : TURNS;
    E.setOwnTeraVisible(ownTera);
    return E.fields(9);
  }
  if (op === 'opening-modal') {
    const {run} = games.get(gameId);
    assert.equal(run.sim.turn, 1);
    const {predict} = require('./opening_modal');
    const attacks = actions.map(a => E.actionToChoice(run.trackers[0], a));
    return predict(run.teams[0][0], run.streams[0].flatMap(chunk => chunk.split('\n')),
      run.sim.request(0), attacks, seeds);
  }
  return batch.map(message => {
    const {id, seed, teamSeeds, root, choices, replacement} = message;
    try {
      if (op === 'save-root') {
        const game = games.get(id);
        const {run} = game;
        assert(earlyJointRoots && game.original && !game.captured);
        assert.equal(root, id + ':' + run.sim.turn);
        assert(run.sim.turn >= 1 && run.sim.turn <= 15 && jointRequest(run, run.sim.pendingSides()));
        roots.set(root, run.snapshot());
        game.captured = true;
        return {id, saved: true};
      }
      if (op === 'new' || op === 'fork') {
        assert(!games.has(id));
        const run = op === 'new'
          ? new TrackedBattle(FORMAT, seed, teamSeeds.map(words => Teams.generate(FORMAT, {seed: words})))
          : TrackedBattle.restore(roots.get(root));
        const game = {run, original: op === 'new', rounds: 0, retries: [0, 0]};
        games.set(id, game);
        if (op === 'fork') {
          run.sim.battle.resetRNG(seed);
          if (earlyJointRoots) {
            game.rootLogStart = run.streams[0].length;
            game.rootTurn = run.sim.turn;
          }
          if (replacement !== undefined) {
            const target = Array.from(run.trackers[0].team.keys())[replacement];
            assert(Number.isInteger(replacement) && replacement >= 0 && replacement < 6 && target);
            game.entry = {target, active: run.sim.battle.sides[0].active[0], turn: run.sim.turn, status: 'pending'};
          }
          const rejected = submit(game, choices, true);
          return {...observe(id, game), rejected, root_traps: rejected};
        }
        return observe(id, game);
      }
      assert.equal(op, 'step');
      const game = games.get(id);
      const rejected = submit(game, choices, false);
      return {...observe(id, game), rejected};
    } catch (error) {
      games.delete(id);
      return {id, error: String(error)};
    }
  });
}

async function main() {
  const input = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
  for await (const line of input) {
    process.stdout.write(JSON.stringify(dispatch(JSON.parse(line))) + '\n');
  }
}
if (require.main === module) {
  main().catch(error => { console.error(error); process.exitCode = 1; });
}
module.exports = {submit, searchView};
