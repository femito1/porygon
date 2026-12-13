'use strict';
const assert = require('node:assert/strict');
const {Teams} = require('../../fastenv/js/battle');
const {start, order, resolve} = require('./focus_sash_probe');
const {publicSetup, candidates} = require('./lead_ko_forecast');

const N = 512;
const SEED = 8264872;
const ROLLS = 4;
const seed = (i, stream) => [SEED >>> 16, SEED & 65535, i, stream];

function values(i, teams, attacks, opposingOrder, offset) {
  return attacks.map(attack => Array.from({length: ROLLS}, (_, j) => {
    const run = start(seed(i, 0), teams);
    const [ours, theirs] = run.sim.battle.sides.map(side => side.active[0]);
    run.sim.battle.resetRNG(seed(i, offset + j));
    resolve(run, [attack, opposingOrder]);
    return (1 + ours.hp / ours.maxhp - theirs.hp / theirs.maxhp) / 2;
  }));
}

function trial(i) {
  const teams = [1, 2].map(side => Teams.generate('gen9randombattle', {seed: seed(i, side)}).slice(0, 1));
  const actual = start(seed(i, 0), teams);
  const setup = JSON.stringify(publicSetup(actual));
  const primary = order(actual, 0);
  const legal = actual.sim.request(0).active[0].moves.filter(m => !m.disabled).length;
  if (legal < 2) return {pair: i, status: 'one_move'};
  const alternate = order(actual, 0, false, primary);
  const attacks = [primary, alternate];
  const hypotheses = [];
  for (const world of candidates(publicSetup(actual))) {
    const proposed = [teams[0], [world.lead]];
    const run = start(seed(i, 0), proposed);
    if (JSON.stringify(publicSetup(run)) !== setup) continue;
    assert.equal(order(run, 0), primary);
    assert.equal(order(run, 0, false, primary), alternate);
    const mean = values(i, proposed, attacks, order(run, 1, true), 16)
      .map(rolls => rolls.reduce((sum, value) => sum + value, 0) / ROLLS);
    hypotheses.push({count: world.count, mean});
  }
  if (!hypotheses.length) return {pair: i, status: 'no_set'};
  const map = hypotheses.reduce((a, b) => b.count > a.count ? b : a).mean;
  const total = hypotheses.reduce((sum, row) => sum + row.count, 0);
  const mixture = [0, 1].map(k => hypotheses.reduce((sum, row) => sum + row.count * row.mean[k], 0) / total);
  const truth = values(i, teams, attacks, order(actual, 1, true), 32);
  return {pair: i, status: 'covered', attacks, candidates: hypotheses.length, map, mixture, truth};
}

const smoke = process.argv[2] === '--smoke';
for (let i = 0; i < (smoke ? 8 : N); i++) {
  console.log(JSON.stringify(trial(smoke ? N + i : i)));
}
