'use strict';
const assert = require('node:assert/strict');
const readline = require('node:readline');
const path = require('node:path');

const build = path.resolve(process.argv[2], 'dist/sim');
const {Battle} = require(path.join(build, 'battle.js'));
const {BattleStream} = require(path.join(build, 'battle-stream.js'));

function restore(root) {
  const battle = Battle.fromJSON(root);
  battle.restart(() => {});
  return battle;
}

function probe({inputlog, side, turn}) {
  const stream = new BattleStream({noCatch: true, keepAlive: true});
  stream.push = () => {};
  stream.pushEnd = () => {};
  const inputs = inputlog.split('\n').filter(line => /^>(start|player|p[12]) /.test(line));
  for (let index = 0; index < inputs.length; index++) {
    const line = inputs[index];
    const battle = stream.battle;
    const command = line.match(/^>(p[12]) (.+)$/);
    if (command && battle?.turn === turn && battle.requestState === 'move' &&
        battle.sides.every(s => s.choice.actions.length === 0)) {
      const second = inputs[index + 1]?.match(/^>(p[12]) (.+)$/);
      if (!second || second[1] === command[1]) return {status: 'unclear_joint_order'};
      const orders = [command, second].map(([, actor, order]) => ({actor, order}));
      const root = JSON.stringify(battle);
      const sacrifice = restore(root);
      for (const {actor, order} of orders) assert(sacrifice.choose(actor, order));
      const focal = sacrifice.getSide(side);
      if (sacrifice.ended) return {status: 'terminal_ko'};
      if (!focal.active[0].fainted || !focal.activeRequest?.forceSwitch?.[0]) {
        return {status: 'no_fainted_active_to_replace'};
      }
      if (sacrifice.sides.some(s => s.id !== side && s.activeRequest?.forceSwitch?.[0])) {
        return {status: 'opponent_also_replaces'};
      }
      const next = inputs[index + 2]?.match(/^>(p[12]) (switch .+)$/);
      if (!next || next[1] !== side) return {status: 'replacement_order_unavailable'};
      const replacement = next[2];
      assert(sacrifice.choose(side, replacement));
      const free = sacrifice.getSide(side).active[0];

      const switchNow = restore(root);
      for (const {actor, order} of orders) {
        if (!switchNow.choose(actor, actor === side ? replacement : order)) {
          return {status: 'switch_rejected'};
        }
      }
      const immediate = switchNow.getSide(side).active[0];
      if (immediate.name !== free.name || immediate.species.name !== free.species.name ||
          immediate.maxhp !== free.maxhp) {
        return {status: 'replacement_identity_changed'};
      }
      return {status: 'compared', entry_hp: free.hp, switch_hp: immediate.hp, max_hp: free.maxhp,
        replacement_fainted_on_switch: immediate.fainted};
    }
    if (battle && battle.turn > turn) break;
    stream._write(line);
  }
  return {status: 'root_unavailable'};
}

(async function main() {
  for await (const line of readline.createInterface({input: process.stdin})) {
    const row = JSON.parse(line);
    const {id, side, turn} = row;
    console.log(JSON.stringify({id, side, turn, ...probe(row)}));
  }
})();
