'use strict';
// The training's own simulator host (fastenv/js/host.js, read and extended here, not copied) that can also play out the move not taken.
// Python asks for a branch in the same STEP message: (slot | 0x80000000, other action). Before any choice of this step is made, the battle is copied (copy.js: same position, same dice), the copy gets the other action and the opponent's same choice, and is then stepped with the ordinary battles. Its rows come back in the same batches, slot = 2 (battles + k) + side with k counting the branches of this process from 0, flag 32; the learner's second decision has flag 64 as well and is the branch's last row, as is a terminal row. No auxiliary targets are made for a branch.
const fs = require('node:fs');
const path = require('node:path');
const Module = require('node:module');
const base = path.join(__dirname, '../../../fastenv/js/host.js');
let source = fs.readFileSync(base, 'utf8');
function put(before, after) {
  if (source.split(before).length !== 2) throw new Error(`host.js has changed: ${before}`);
  source = source.replace(before, () => after);
}
put('const slots = Array.from({length: args.battles}, (_, i) => new Slot(i));', `const slots = Array.from({length: args.battles}, (_, i) => new Slot(i));
const {copy} = require(${JSON.stringify(path.join(__dirname, 'copy.js'))});
const branches = new Map();
let nBranches = 0;
class Branch {
  constructor(slot, side, action) {
    const c = copy(slot.battle, slot.trackers);
    this.i = args.battles + nBranches++; this.branch = true; this.mine = side; this.mineSeen = 0;
    this.battle = c.sim; this.trackers = c.trackers; this.auxTeams = slot.auxTeams; this.dynBot = slot.dynBot;
    this.value = slot.value.slice(); this.lastAction = slot.lastAction.slice(); this.choice = slot.choice.slice();
    this.rejected = [false, false]; this.first = [false, false]; this.crashed = false; this.retries = [0, 0]; this.oppPrev = [[-1, 0, 0, 0], [-1, 0, 0, 0]];
    this.choice[side] = E.actionToChoice(this.trackers[side], action); this.lastAction[side] = action;
    branches.set(this.i, this);
  }
}
const slotOf = i => i < args.battles ? slots[i] : branches.get(i);
function emitBranch(slot) {
  const b = slot.battle, me = slot.mine, again = slot.rejected[me];
  if (slot.dynBot !== null) botAct(slot);
  if (b.ended || slot.crashed || b.turn >= args.maxTurns) { row(slot, me, false, true); V.flags[n - 1] |= 32 | (slot.crashed ? 128 : 0); branches.delete(slot.i); return; }
  if (slot.trackers[me].decisionPending && !again && ++slot.mineSeen === 2) { row(slot, me, true, false); V.flags[n - 1] |= 32 | 64; branches.delete(slot.i); return; }
  for (const side of slot.dynBot !== null ? [me] : [0, 1]) if (slot.trackers[side].decisionPending) { row(slot, side, true, false); V.flags[n - 1] |= 32; }
}`);
put('if (E.encodeAux) E.encodeAux(', 'if (E.encodeAux && !slot.branch) E.encodeAux(');
put('function emitSlot(slot) {', 'function emitSlot(slot) {\n  if (slot.branch) { emitBranch(slot); return; }');
put('  touched.clear();', '  touched.clear();\n  const asked = [];');
put('    const slot = slots[s >> 1], side = s & 1;', '    if (s >= 0x80000000) { asked.push([s - 0x80000000, action]); continue; }\n    const slot = slotOf(s >> 1), side = s & 1;');
put('  for (const slot of touched) {\n    const b = slot.battle;', '  for (const [s, action] of asked) touched.add(new Branch(slots[s >> 1], s & 1, action));\n  for (const slot of touched) {\n    const b = slot.battle;');
const m = new Module(base, module);
m.filename = base; m.paths = Module._nodeModulePaths(path.dirname(base));
m._compile(source, base);
