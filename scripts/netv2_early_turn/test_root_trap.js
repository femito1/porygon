'use strict';
const assert = require('node:assert/strict');
const {TrackedBattle} = require('./clone');
const {submit} = require('./pilot_host');
const E = require('../../fastenv/js/encoder_v2');

const set = (species, ability, move) => ({name: species, species, ability, moves: [move], level: 75});
const teams = [
  [set('Pikachu', 'Static', 'Thunderbolt'), set('Charizard', 'Blaze', 'Flamethrower')],
  [set('Gothitelle', 'Shadow Tag', 'Psychic'), set('Bulbasaur', 'Overgrow', 'Tackle')],
];
const original = new TrackedBattle('gen9randombattle', [9, 10, 11, 12], teams);
const run = TrackedBattle.restore(original.snapshot());
const game = {run, rounds: 0, retries: [0, 0]};
assert(run.sim.request(0).active[0].maybeTrapped);
assert(E.validChoices(run.trackers[0]).includes('switch Charizard'));
assert.deepEqual(submit(game, [{side: 0, action: 1}, {side: 1, action: 6}], true), [0]);
assert.deepEqual(run.sim.pendingSides(), [0], 'opponent choice must stay committed');
assert(run.trackers[0].trapped);
assert(!E.validChoices(run.trackers[0]).includes('switch Charizard'));
assert.deepEqual(submit(game, [{side: 0, action: 6}], false), []);
assert.equal(run.sim.turn, 2);
assert.equal(original.sim.turn, 1);
assert.throws(() => submit({run: original}, [{side: 0, action: -2}, {side: 1, action: 6}], true),
  /outside own-side mask/);

const mirror = new TrackedBattle('gen9randombattle', [9, 10, 11, 12], [
  [set('Ditto', 'Imposter', 'Transform'), set('Reuniclus', 'Magic Guard', 'Psychic')],
  [set('Reuniclus', 'Magic Guard', 'Recover'), set('Bulbasaur', 'Overgrow', 'Tackle')],
]);
const clone = TrackedBattle.restore(mirror.snapshot());
assert.equal(E.actionToChoice(clone.trackers[0], 1), 'switch Reuniclus');
assert.deepEqual(submit({run: clone, rounds: 0, retries: [0, 0]},
  [{side: 0, action: 1}, {side: 1, action: 6}], false), []);
assert(clone.streams[0].includes("|error|[Invalid choice] Can't switch: You can't switch to an active Pokémon"));
assert.equal(clone.sim.request(0).side.pokemon.find(mon => mon.active).ident, 'p1: Reuniclus');
console.log('ROOT-TRAP-PASS');
