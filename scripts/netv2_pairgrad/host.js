'use strict';
// The ledger's simulator host (scripts/netv2_ledger/host.js) with two more operations for screen.py:
// twin: a copy of saved root `root` that plays on with the SAME dice as the original (a fork gives it new ones) and the given choices; bot: what one of the training's simple bots would do.
const readline = require('node:readline');
const H = require('../netv2_ledger/host');
const {TrackedBattle} = require('../netv2_early_turn/clone');
const BOTS = require('../../fastenv/js/bots');
const E = require('../../fastenv/js/encoder_v2');

const FIELDS = E.fields(9);

function twin({id, root, choices}) {
  H.games.set(id, {run: TrackedBattle.restore(H.roots.get(root)), rounds: 0, retries: [0, 0]});
  return H.handle('step', {id, choices});
}

/** The bot's order as one of the network's actions; where it has none (null, or an order that is no legal action), action -1: the caller draws a legal one, as the training does. */
function bot({id, side, name}) {
  const t = H.games.get(id).run.trackers[side], mask = new Uint8Array(E.nActions(9));
  E.actionMask(t, mask);
  let order = null;
  try { order = {heuristic: BOTS.heuristic, max_power: BOTS.maxPower}[name](t); } catch { /* the training plays a random order then */ }
  for (let a = 0; order !== null && a < mask.length; a++) if (mask[a] && E.actionToChoice(t, a) === order) return {id, side, action: a};
  return {id, side, action: -1, order};
}

const base64 = obs => Buffer.concat(FIELDS.map(([n, d]) => Buffer.from(({f32: Float32Array, i16: Int16Array, u8: Uint8Array})[d].from(obs[n]).buffer))).toString('base64');

async function main() {
  for await (const line of readline.createInterface({input: process.stdin, crlfDelay: Infinity})) {
    const {op, batch} = JSON.parse(line);
    let reply;
    if (op === 'hello') { E.setOwnTeraVisible(true); reply = FIELDS; }
    else {
      reply = batch.map(message => {
        try {
          const out = op === 'twin' ? twin(message) : op === 'bot' ? bot(message) : H.handle(op, message);
          for (const d of out.decisions || []) d.obs = base64(d.obs);
          return out;
        } catch (error) {
          H.games.delete(message.id);
          if (process.env.TRACE) console.error(error.stack);
          return {id: message.id, error: String(error)};
        }
      });
    }
    process.stdout.write(JSON.stringify(reply) + '\n');
  }
}
if (require.main === module) main().catch(error => { console.error(error); process.exitCode = 1; });
