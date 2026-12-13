'use strict';
const assert = require('node:assert/strict');
const {TrackedBattle} = require('./clone');

// A controlled mechanics example. The two branches bring in the same replacement.
const teams = [
  [
    {species: 'Magikarp', level: 1, ability: 'Swift Swim', moves: ['Splash']},
    {species: 'Lapras', nature: 'Modest', ability: 'Shell Armor', evs: {spa: 252}, moves: ['Ice Beam']},
  ],
  [
    {species: 'Garchomp', nature: 'Jolly', ability: 'Rough Skin', item: 'Choice Band',
      evs: {atk: 252, spe: 252}, moves: ['Earthquake']},
  ],
];

const battle = new TrackedBattle('gen9customgame', [61, 71, 81, 91], teams);
for (const side of battle.sim.pendingSides()) assert(battle.sim.choose(side, 'default'));
const root = battle.snapshot();
assert.equal(battle.sim.turn, 1);

function play(order) {
  const branch = TrackedBattle.restore(root);
  assert(branch.sim.choose(0, order));
  assert(branch.sim.choose(1, 'move 1'));
  if (order === 'move 1') {
    assert(branch.sim.request(0).forceSwitch);
    assert(branch.sim.choose(0, 'switch 2'));
  }
  const entering = branch.sim.battle.sides[0].active[0];
  assert.equal(entering.species.name, 'Lapras');
  const {hp: entryHP, maxhp: maxHP} = entering;
  while (!branch.sim.ended) {
    for (const side of branch.sim.pendingSides()) assert(branch.sim.choose(side, 'default'));
    assert(branch.sim.turn <= 6, 'fixture did not finish on schedule');
  }
  return {entryHP, maxHP, winner: branch.sim.winner, turns: branch.sim.turn};
}

const sacrifice = play('move 1');
const switchNow = play('switch 2');
assert.equal(sacrifice.entryHP, sacrifice.maxHP);
assert(switchNow.entryHP < switchNow.maxHP);
assert.equal(sacrifice.winner, 'p1');
assert.equal(switchNow.winner, 'p2');
console.log(JSON.stringify({sacrifice, switchNow}));
