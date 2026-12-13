'use strict';
const assert = require('node:assert/strict');
const {start, order, resolve} = require('./focus_sash_probe');
const {candidates} = require('./lead_ko_forecast');

function opening(lines) {
  return lines.filter(line => line && !/^\|(t:|request|teamsize)\|/.test(line));
}

function moveOptions(request) {
  return JSON.stringify(request.active[0].moves.slice().sort((a, b) => a.id.localeCompare(b.id)));
}

// The miniature forecast has one lead per side. The real continuation still has both complete teams.
function predict(ownLead, messages, request, attacks, seeds) {
  assert(attacks.every(move => /^move [a-z0-9]+$/.test(move)));
  const setup = opening(messages);
  const signature = JSON.stringify(setup);
  const knownMoves = moveOptions(request);
  let world = null;
  for (const row of candidates(setup)) {
    if (world && row.count <= world.count) continue;
    const teams = [[ownLead], [row.lead]];
    const run = start(seeds[0], teams);
    if (JSON.stringify(opening(run.streams[0])) !== signature || moveOptions(run.sim.request(0)) !== knownMoves) continue;
    world = {count: row.count, teams, reply: order(run, 1, true)};
  }
  if (!world) return {reason: 'no_set'};
  const values = attacks.map(attack => {
    let total = 0;
    for (const seed of seeds.slice(1)) {
      const run = start(seeds[0], world.teams);
      const [ours, theirs] = run.sim.battle.sides.map(side => side.active[0]);
      run.sim.battle.resetRNG(seed);
      resolve(run, [attack, world.reply]);
      total += (1 + ours.hp / ours.maxhp - theirs.hp / theirs.maxhp) / 2;
    }
    return total / (seeds.length - 1);
  });
  return {values, reason: values[1] - values[0] >= 0.025 ? 'override' : 'margin'};
}

module.exports = {predict};
