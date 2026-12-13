'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const zlib = require('node:zlib');
const {Teams} = require('../../fastenv/js/battle');
const {start, order, resolve} = require('./focus_sash_probe');

const N = 512;
const SEED = 8264871;
const ROLLS = 8;
const STATS = ['hp', 'atk', 'def', 'spa', 'spd', 'spe'];
const DATA = path.join(__dirname, '../../src/porygon/data/gen9randombattle_library.json.gz');
const library = JSON.parse(zlib.gunzipSync(fs.readFileSync(DATA))).species;
const alias = require('../../fastenv/js/tables/gen9_lib_v2.json').setSpecies;

const seed = (i, stream) => [SEED >>> 16, SEED & 65535, i, stream];
const norm = s => s.toLowerCase().replace(/[^a-z0-9]/g, '');
const spread = (text, fallback) => Object.fromEntries(STATS.map((stat, i) =>
  [stat, text ? Number(text.split(',')[i]) : fallback]));

function publicSetup(run) {
  return run.streams[0].filter(line => line && !line.startsWith('|t:|'));
}

function candidates(setup) {
  const lead = setup.find(line => line.startsWith('|switch|p2a:'));
  assert(lead, 'public setup is missing the opposing lead');
  const [, , ident, details] = lead.split('|');
  const [species, ...tags] = details.split(', ');
  const id = norm(species);
  const entry = library[id] || library[alias[id]];
  if (!entry) return [];
  const level = Number(tags.find(tag => /^L\d+$/.test(tag))?.slice(1) || 100);
  const gender = tags.find(tag => tag === 'F' || tag === 'M') || '';
  return entry.sets.map(([moves, ability, item, role, evs, ivs, teraType, count, leadCount]) => ({
    count, leadCount,
    lead: {
      name: ident.slice('p2a: '.length), species, level, gender, shiny: tags.includes('shiny'),
      moves: moves.split(','), ability, item, role, evs: spread(evs, 85), ivs: spread(ivs, 31), teraType,
    },
  }));
}

function simulate(i, teams, orders, offset) {
  return Array.from({length: ROLLS}, (_, j) => {
    const run = start(seed(i, 0), teams);
    run.sim.battle.resetRNG(seed(i, offset + j));
    const outcome = resolve(run, orders);
    return [Number(outcome[1].fainted), Number(outcome[0].fainted)];
  });
}

function weighted(rows, weight) {
  const total = rows.reduce((sum, row) => sum + weight(row), 0);
  return [0, 1].map(k => rows.reduce((sum, row) => sum + weight(row) * row.mean[k], 0) / total);
}

function trial(i) {
  const teams = [1, 2].map(side => Teams.generate('gen9randombattle', {seed: seed(i, side)}).slice(0, 1));
  const observed = start(seed(i, 0), teams);
  const setup = publicSetup(observed);
  const own = order(observed, 0);
  const hypotheses = [];
  for (const world of candidates(setup)) {
    const proposed = [teams[0], [world.lead]];
    const run = start(seed(i, 0), proposed);
    if (JSON.stringify(publicSetup(run)) !== JSON.stringify(setup)) continue;
    assert.equal(order(run, 0), own, 'same public setup changed the focal order');
    const outcomes = simulate(i, proposed, [own, order(run, 1, true)], 16);
    const mean = [0, 1].map(k => outcomes.reduce((sum, row) => sum + row[k], 0) / ROLLS);
    hypotheses.push({...world, mean});
  }
  if (!hypotheses.length) return {pair: i, candidates: 0};
  const map = hypotheses.reduce((a, b) => b.count > a.count ? b : a);
  return {
    pair: i, candidates: hypotheses.length,
    map: map.mean,
    mixture: weighted(hypotheses, row => row.count),
    leadMixture: weighted(hypotheses, row => row.leadCount + 0.01 * row.count),
    truth: simulate(i, teams, [own, order(observed, 1, true)], 32),
  };
}

if (require.main === module) {
  const smoke = process.argv[2] === '--smoke';
  const size = smoke ? 8 : N;
  for (let i = 0; i < size; i++) {
    const result = trial(smoke ? N + i : i);
    if (result.candidates) assert(result.truth.length === ROLLS);
    console.log(JSON.stringify(result));
  }
}
module.exports = {publicSetup, candidates};
