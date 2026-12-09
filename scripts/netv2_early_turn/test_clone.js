'use strict';
const assert = require('assert');
const path = require('path');
const {TrackedBattle} = require('./clone');
const FE = path.resolve(__dirname, '../../fastenv/js');
const {Teams, PS_DIR} = require(path.join(FE, 'ps'));
const E = require(path.join(FE, 'encoder_v2'));

function observation(run, side) {
  const obs = E.allocate(E.fields(9), 1);
  E.encodeFields(run.trackers[side], obs, 0);
  const mask = new Uint8Array(E.nActions(9));
  E.actionMask(run.trackers[side], mask, 0);
  return {obs: Object.fromEntries(Object.entries(obs).map(([k, v]) => [k, Array.from(v)])),
    mask: Array.from(mask)};
}

function equal(a, b) {
  assert.equal(a.sim.turn, b.sim.turn);
  assert.equal(a.sim.ended, b.sim.ended);
  assert.equal(a.sim.winner, b.sim.winner);
  assert.deepStrictEqual(a.sim.pendingSides(), b.sim.pendingSides());
  assert.deepStrictEqual(a.streams, b.streams);
  for (const s of [0, 1]) {
    assert.deepStrictEqual(a.sim.request(s), b.sim.request(s));
    assert.deepStrictEqual(observation(a, s), observation(b, s));
    assert.deepStrictEqual(E.validChoices(a.trackers[s]), E.validChoices(b.trackers[s]));
  }
}

function choices(run, step) {
  return run.sim.pendingSides().map(s => {
    const legal = E.validChoices(run.trackers[s]);
    assert(legal.length > 0);
    return [s, legal[(step * 13 + s * 7) % legal.length]];
  });
}

function play(run, actions) {
  for (const [s, choice] of actions) assert(run.sim.choose(s, choice), `rejected ${s}: ${choice}`);
}

function finishEqual(a, b) {
  let rounds = 0;
  while (!a.sim.ended && rounds < 2000) {
    const actions = choices(a, rounds++);
    play(a, actions);
    play(b, actions);
    equal(a, b);
  }
  assert(a.sim.ended, 'full continuation did not finish');
  return rounds;
}

function main() {
  // Freeze log timestamps so private-stream equality tests compare every byte, including |t:| metadata.
  const clock = Date.now;
  Date.now = () => 1700000000000;
  try {
    const format = 'gen9randombattle';
    const teams = [[1, 2, 3, 4], [5, 6, 7, 8]].map(seed => Teams.generate(format, {seed}));
    const original = new TrackedBattle(format, [9, 10, 11, 12], teams);
    let steps = 0;
    while (original.sim.turn < 5 && !original.sim.ended && steps < 100) {
      play(original, choices(original, steps++));
    }
    assert.equal(original.sim.turn, 5);
    assert.deepStrictEqual(original.sim.pendingSides(), [0, 1]);
    for (const side of [0, 1]) {
      const req = original.sim.request(side);
      assert(req.active && !req.forceSwitch && !req.wait && !req.teamPreview);
      assert.equal(original.sim.battle.sides[side].choice.actions.length, 0);
    }
    const root = original.snapshot();
    if (process.argv.includes('--search-fixture')) {
      const {searchView} = require('./pilot_host');
      const payload = JSON.stringify(searchView(original));
      const hidden = original.sim.battle.sides[1].pokemon.find(p =>
        !p.isActive && !original.streams[0].some(line => line.includes(`: ${p.name}`)));
      assert(hidden, 'fixture must have an unrevealed opponent');
      hidden.item = hidden.item === 'leftovers' ? 'lifeorb' : 'leftovers';
      assert.equal(JSON.stringify(searchView(original)), payload, 'hidden bench item leaked into search');
      console.log(payload);
      return;
    }
    const before = JSON.stringify(root);
    const clone = TrackedBattle.restore(root);
    equal(original, clone);
    const untouched = TrackedBattle.restore(root), modified = TrackedBattle.restore(root);
    const untouchedBefore = untouched.snapshot();
    play(modified, choices(modified, 0));
    assert.deepStrictEqual(untouched.snapshot(), untouchedBefore, 'branches share mutable state');
    const rounds = finishEqual(original, clone);
    assert.equal(JSON.stringify(root), before, 'continuation mutated captured root');
    assert.equal(TrackedBattle.restore(root).sim.turn, 5, 'clone mutated future restores');

    const seededA = TrackedBattle.restore(root), seededB = TrackedBattle.restore(root);
    seededA.sim.battle.resetRNG([101, 102, 103, 104]);
    seededB.sim.battle.resetRNG([101, 102, 103, 104]);
    const seededRounds = finishEqual(seededA, seededB);
    assert.equal(JSON.stringify(root), before);

    let forced = 0;
    for (const side of [0, 1]) {
      for (const action of E.validChoices(TrackedBattle.restore(root).trackers[side])) {
        const branch = TrackedBattle.restore(root);
        assert(branch.sim.choose(side, action), `legal root action rejected: ${action}`);
        assert.equal(JSON.stringify(root), before);
        forced++;
      }
    }
    console.log(JSON.stringify({status: 'CLONE-PARITY-PASS', ps: PS_DIR, root_turn: 5,
      terminal_turn: original.sim.turn, winner: original.sim.winner, continuation_rounds: rounds,
      reseeded_terminal_turn: seededA.sim.turn, reseeded_continuation_rounds: seededRounds,
      accepted_forced_root_actions: forced, checks: ['private_streams', 'requests', 'own_observations',
        'masks', 'choices', 'winner', 'root_isolation', 'reset_rng']}));
  } finally {
    Date.now = clock;
  }
}

if (require.main === module) main();
