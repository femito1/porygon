'use strict';
// Turn-one simulator intervention. The order selector uses each player's own request and the opposing lead's public species.
const assert = require('node:assert/strict');
const {SimBattle, Teams} = require('../../fastenv/js/battle');

const FORMAT = 'gen9randombattle';
const SEED = 8264870;
const PAIRS = 2048;

function start(seed, teams) {
  const streams = [[], []];
  const sim = new SimBattle(FORMAT, seed, structuredClone(teams), {
    onLog: (side, text) => streams[side].push(...text.split('\n')),
    keepRequestJSON: false,
  });
  sim.start();
  assert.equal(sim.turn, 1);
  return {sim, streams};
}

function order({sim, streams}, side, tieById = false, excluded = null) {
  const foe = `p${2 - side}a:`;
  const lead = streams[side].find(line => line.startsWith(`|switch|${foe}`));
  assert(lead, 'missing public lead');
  const dex = sim.battle.dex;
  const species = dex.species.get(lead.split('|')[3].split(',')[0]);
  const own = sim.request(side).side.pokemon.find(mon => mon.active);
  const ownTypes = dex.species.get(own.details.split(',')[0]).types;
  let selected = null;
  let selectedId = '';
  let best = -Infinity;
  sim.request(side).active[0].moves.forEach((slot, i) => {
    const choice = `move ${i + 1}`;
    if (slot.disabled || choice === excluded) return;
    const move = dex.moves.get(slot.id);
    const typeMod = dex.getImmunity(move.type, species.types) ? 2 ** dex.getEffectiveness(move.type, species.types) : 0;
    const value = move.basePower * typeMod * (ownTypes.includes(move.type) ? 1.5 : 1) *
      (move.accuracy === true ? 1 : move.accuracy / 100);
    if (value > best || (tieById && value === best && slot.id < selectedId)) {
      best = value;
      selected = choice;
      selectedId = slot.id;
    }
  });
  assert(selected, 'no legal turn-one move');
  return selected;
}

function resolve({sim, streams}, orders) {
  const leads = sim.battle.sides.map(side => side.active[0]);
  const ends = streams.map(s => s.length);
  orders.forEach((choice, side) => assert(sim.choose(side, choice), `rejected: ${choice}`));
  const events = streams.map((s, side) => s.slice(ends[side]));
  return leads.map((lead, side) => {
    const p = `p${side + 1}a:`;
    return {
      fainted: lead.fainted,
      usedSash: events[side].some(line => line.startsWith(`|-enditem|${p}`) && line.includes('|Focus Sash')),
      moved: events[side].some(line => line.startsWith(`|move|${p}`)),
    };
  });
}

function ablate(seed, teams, orders, side) {
  const control = structuredClone(teams);
  assert.equal(control[side][0].item.toLowerCase().replace(/[^a-z]/g, ''), 'focussash');
  control[side][0].item = '';
  return resolve(start(seed, control), orders);
}

function smoke() {
  const make = (species, ability, moves, item = '') => ({name: species, species, ability, moves, item, level: 100});
  const teams = [
    [make('Mewtwo', 'Pressure', ['psychic']), make('Blissey', 'Natural Cure', ['tackle'])],
    [make('Caterpie', 'Shield Dust', ['tackle'], 'Focus Sash'), make('Pikachu', 'Static', ['tackle'])],
  ];
  const seed = [1, 2, 3, 4], actual = start(seed, teams);
  const choices = [order(actual, 0), order(actual, 1)];
  const withItem = resolve(actual, choices);
  const without = ablate(seed, teams, choices, 1);
  assert.deepEqual(withItem[1], {fainted: false, usedSash: true, moved: true});
  assert.deepEqual(without[1], {fainted: true, usedSash: false, moved: false});
}

function main() {
  smoke();
  if (process.argv[2] === '--smoke') return;
  for (let i = 0; i < PAIRS; i++) {
    const teams = [1, 2].map(side => Teams.generate(FORMAT, {seed: [SEED >>> 16, SEED & 65535, i, side]}));
    const seed = [SEED >>> 16, SEED & 65535, i, 0];
    const run = start(seed, teams);
    const orders = [order(run, 0), order(run, 1)];
    const actual = resolve(run, orders);
    const leads = teams.map(([lead], side) => {
      const sash = lead.item.toLowerCase().replace(/[^a-z]/g, '') === 'focussash';
      assert(sash || !actual[side].usedSash, 'unexpected Sash source in turn-one result');
      const control = sash ? ablate(seed, teams, orders, side) : null;
      return {species: lead.species, sash, actual: actual[side],
        without: control && control[side],
        foeFainted: actual[1 - side].fainted, foeFaintedWithout: control && control[1 - side].fainted};
    });
    console.log(JSON.stringify({pair: i, seed, orders, leads}));
  }
}

if (require.main === module) main();
module.exports = {start, order, resolve};
