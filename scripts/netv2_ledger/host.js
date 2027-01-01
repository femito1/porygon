'use strict';
// Self-play with uniformly sampled joint decisions saved as roots, and one-turn forks of those roots.
const assert = require('node:assert/strict');
const readline = require('node:readline');
const {TrackedBattle} = require('../netv2_early_turn/clone');
const {SideTracker} = require('../../fastenv/js/tracker');
const {submit} = require('../netv2_early_turn/pilot_host');
const {Teams, PRNG, Dex, toID} = require('../../fastenv/js/ps');
const E = require('../../fastenv/js/encoder_v2');
const W = require('./worlds');
const {importRun, startOfTurn} = require('./importer');
const {mirror, maxima} = require('./mirror');
const D = require('../netv2_deduce/evidence');

const FORMAT = 'gen9randombattle';
const MAX_ROUNDS = 2000;
const games = new Map();
const roots = new Map();
const stories = new Map();  // scripts/netv2_deduce: what each running battle has shown so far

/** The evidence of saved root `saved`, read on from the last time; the oldest battles are forgotten. */
function story(saved) {
  const x = D.follow(stories, saved.name, saved.stream, saved.focal, saved.username);
  stories.delete(saved.name); stories.set(saved.name, x);
  if (stories.size > 256) stories.delete(stories.keys().next().value);
  return x;
}

let pika = null;  // rust/pikanode/pika.js: op `world` saves its worlds for the Rust simulator, and forks of them run there
let packed = false;  // deep.py: each observation as one base64 string of its fields' raw bytes, in the order of E.fields(9)

function view(tracker) {
  const obs = E.allocate(E.fields(9), 1);
  E.encodeFields(tracker, obs, 0);
  if (packed) return Buffer.concat(E.fields(9).map(([name]) => Buffer.from(obs[name].buffer, obs[name].byteOffset, obs[name].byteLength))).toString('base64');
  return Object.fromEntries(Object.entries(obs).map(([name, data]) => [name, Array.from(data)]));
}

function joint(run, sides) {
  return sides.length === 2 && sides.every(side => {
    const req = run.sim.request(side);
    return req.active && !req.forceSwitch && !req.wait && !req.teamPreview &&
      (run.pika || run.sim.battle.sides[side].choice.actions.length === 0);
  });
}

function observe(id, game) {
  const {sim, trackers} = game.run;
  if (sim.ended || game.rounds >= MAX_ROUNDS) {
    games.delete(id);
    const seat = game.run.pika || !sim.ended ? -1 : sim.battle.sides.findIndex(s => s.name === sim.winner);  // a real client's battle has the players' names
    const last = {id, turn: sim.turn, terminal: sim.ended, winner: !sim.ended ? null : seat >= 0 ? ['p1', 'p2'][seat] : sim.winner};
    if (game.run.pika) sim.drop();
    return last;
  }
  const sides = sim.pendingSides();
  assert(sides.length > 0, 'waiting without a pending choice');
  return {id, turn: sim.turn, joint: joint(game.run, sides),
    decisions: sides.map(side => ({side, obs: view(trackers[side])}))};
}

const battleName = s => Dex.species.get(s).name;

const MUTE = {onLog() {}, onRequest() {}, onError() {}, markChosen() {}};

// Honest forks: only the focal side has a tracker; the opponent's forced switches are drawn at random here.
function hobserve(id, game) {
  const {run, honest: {focal, prng}} = game;
  const opp = 1 - focal;
  for (;;) {
    const {sim} = run;
    if (sim.ended || game.rounds >= MAX_ROUNDS) {
      games.delete(id);
      return {id, turn: sim.turn, terminal: sim.ended, winner: sim.ended ? sim.winner : null};
    }
    const sides = sim.pendingSides();
    assert(sides.length > 0, 'waiting without a pending choice');
    if (joint(run, sides)) return {id, turn: sim.turn, joint: true, decisions: [{side: focal, obs: view(run.trackers[focal])}]};
    if (sides.includes(opp)) {
      const req = sim.request(opp);
      if (game.honest.minrep && req.forceSwitch && !sim.battle.sides[opp].slotConditions.some(c => c.revivalblessing)) {  // Revival Blessing picks a fainted Pokemon: left to the default  // the caller copies this fork once per replacement (op branch)
        const side = sim.battle.sides[opp];
        const options = side.pokemon.map((p, i) => [p, i]).filter(([p]) => !p.fainted && !p.isActive).map(([, i]) => `switch ${i + 1}`);
        if (options.length > 1) return {id, turn: sim.turn, joint: false, branch: options};
      }
      const choice = req.forceSwitch ? W.randomSwitch(sim.battle, opp, prng) : 'default';
      if (!sim.choose(opp, choice)) assert(sim.choose(opp, 'default'), 'opponent default rejected');
      game.rounds++;
      continue;
    }
    return {id, turn: sim.turn, joint: false, decisions: [{side: focal, obs: view(run.trackers[focal])}]};
  }
}

const extTrackers = new Map();

/** Save a battle as root `id`: in the Rust simulator if it is on and has a place for everything in this position, otherwise in Showdown (returns why). */
function saveWorld(id, battle, trackers, snapshot) {
  let refused;
  if (pika) {
    try {
      roots.set(id, {kind: 'pika', root: new pika.PikaRoot(battle, trackers, Teams)});
      return refused;
    } catch (error) { refused = String(error.message); }
  }
  roots.set(id, snapshot());
  return refused;
}

const dropGame = id => { const g = games.get(id); if (g && g.run.pika) g.run.sim.drop(); return games.delete(id); };
const dropRoot = id => { const r = roots.get(id); if (r && r.kind === 'pika') r.root.drop(); return roots.delete(id); };

function handle(op, {id, seed, teamSeeds, root, choices, focal, worldSeed, replySeed, probs, action, resample, stream, username, minrep, replacement, itemFix, real, know, named, team, look, exact, tables, deduce}) {
  if (op === 'isave') {  // keep only what the focal player has seen: its own message stream
    const {run} = games.get(id);
    assert(run.sim.pendingSides().includes(focal));
    roots.set(root, {kind: 'import', stream: run.streams[focal].slice(), focal, name: `${id}|${focal}`});
    return {id};
  }
  // external play: a root from a client's own message stream (no simulator state behind it)
  if (op === 'ext') {
    const t = new SideTracker({format: FORMAT, side: focal, username});
    for (const message of stream) t.onLog(message);
    const req = t.lastRequest;
    extTrackers.set(id, t);
    roots.set(id, {kind: 'import', stream: stream.slice(), focal, username, name: `${focal}|${stream[0]}`});
    const mon = req && req.side.pokemon;
    return {id, obs: view(t), move: !!(req && req.active && !req.forceSwitch && !req.wait), turn: t.turn,
      faint: !!(req && req.forceSwitch && req.forceSwitch[0] && mon[0].condition.endsWith(' fnt') && !mon.some(r => r.reviving))};
  }
  if (op === 'echoice') {
    const t = extTrackers.get(id), target = action < 6 ? [...t.team.keys()][action] : null;
    const slot = target === null ? -1 : t.lastRequest.side.pokemon.findIndex(p => p.ident === target && !p.active);  // a transformed active can shadow a name
    return {id, choice: slot >= 0 ? `switch ${slot + 1}` : E.actionToChoice(t, action)};
  }
  if (op === 'revealed') {  // evidence.py: what a client has seen of the opponent's sets so far
    const t = extTrackers.get(id);
    return {id, mons: [...t.oppTeam].map(([key, m]) => { const v = E.oppView(t, m); return {key, moves: v.revealed, ability: v.ability, item: v.item, tera: v.tera}; })};
  }
  if (op === 'oracle') {  // scripts/netv2_beliefs, evaluation only: what the network would see if it knew the real sets of the Pokemon already seen
    const {run} = games.get(id), t = run.trackers[focal];
    t.believe = W.beliefs(t, [[1, W.truth(run.sim.battle, t, 1 - focal, 'seen').seen]]);
    const obs = view(t);
    t.believe = undefined;
    // where the told chances can be wrong (audits/R52-beliefs-training.md)
    const why = new Set(), mons = run.sim.battle.sides[1 - focal].pokemon;
    for (const [key, m] of t.oppTeam) {
      const p = mons.find(x => x.fullname === key);
      if (!p) { why.add('name'); continue; }
      if (p.item !== toID(p.set.item)) why.add('item gone or swapped');
      if (p.transformed || p.illusion) why.add('copy or disguise');
      if (p.species.baseSpecies !== p.set.species && p.species.name !== battleName(p.set.species)) why.add('forme');
      if (E.oppView(t, m).revealed.some(x => !p.set.moves.map(toID).includes(x))) why.add('a move that is not its own');
    }
    if (mons.some(p => p.illusion)) why.add('copy or disguise');
    return {id, obs, same: view(t), unclean: [...why]};
  }
  if (op === 'tilt') {  // scripts/netv2_beliefs/weigh.py: what a player would see if only the chances of hidden moves were other ones, every move in its usual slot
    const {run} = games.get(id), t = run.trackers[focal], mons = [...t.oppTeam].map(([key, m]) => [key, m, E.oppView(t, m)]);
    const shown = f => {
      for (const [key, m, v] of mons) m.v2view = {...v, probs: v.probs.map((p, j) => (v.known[j] ? p : f(key, v.mids[j], p)))};
      const obs = view(t);
      for (const [, m, v] of mons) m.v2view = v;
      return obs;
    };
    const real = W.truth(run.sim.battle, t, 1 - focal, 'seen').seen;  // evaluation only
    return {id, same: shown((k, m, p) => p), obs: tables.map(x => shown((k, m, p) => Math.min(1, p * (x[k]?.[m] ?? 1)))),
      real: shown((k, m, p) => (real.has(k) ? Number(real.get(k).moves.includes(m)) : p)), hidden: Object.fromEntries(mons.map(([key, , v]) => [key, v.mids.filter((m, j) => !v.known[j])]))};
  }
  if (op === 'grade') {  // scripts/netv2_deduce, evaluation only: the chances of the real sets, as drawn now and with what the battle has shown
    const {run} = games.get(id), t0 = process.hrtime.bigint(), x = story({name: `${id}|${focal}`, stream: run.streams[focal], focal});
    const ms = Number(process.hrtime.bigint() - t0) / 1e6;
    return {id, rows: require('../netv2_deduce/grade').grade(run.sim.battle, run.trackers[focal], focal, x), ms, why: Object.fromEntries(x.why)};
  }
  if (op === 'stream') return {id, stream: games.get(id).run.streams[focal]};  // deep.py --streams
  if (op === 'eforget') { extTrackers.delete(id); roots.delete(id); return {id}; }
  // one sampled world as a complete two-player battle, saved as root `id`: the opposing side gets its own stream and tracker, so both
  // players can be played by the network from their own point of view (ops fork and step)
  if (op === 'world' && real) {  // evaluation only (terminal.py): the true battle of live game `root` in place of a sampled world
    const {run} = games.get(root);
    assert(pika && joint(run, run.sim.pendingSides()));
    return {id, sampled: true, obs: view(run.trackers[1 - focal]), refused: saveWorld(id, run.sim.battle, run.trackers, () => run.snapshot())};
  }
  if (op === 'world') {
    const saved = roots.get(root), opp = 1 - saved.focal;
    const run = importRun(saved.stream, saved.focal, seed, new PRNG(worldSeed.map((x, i) => (x + 7919 * (i + 1)) & 0xffff)), saved.username, true);
    const battle = run.sim.battle, own = battle.sides[saved.focal].active[0];
    battle.prng = new PRNG(seed);
    assert(!own.hp || own.baseAbility !== 'illusion', 'own Illusion user is active');  // whether its disguise still holds is not rebuilt
    const truth = know ? W.truth(games.get(root).run.sim.battle, run.trackers[saved.focal], opp, know) : Array.isArray(team) ? W.imposed(run.trackers[saved.focal], team) : null;  // belief.py, evaluation only; `team` (evidence.py): a team drawn later in the same battle
    if (Array.isArray(team) && !truth) return {id, sampled: false, reason: 'another Pokemon was seen here'};
    const taken = team ? new Map() : null;
    const byRules = exact ? {failed: false} : null;
    if (!W.resample(battle, run.trackers[saved.focal], opp, new PRNG(worldSeed), true, truth, taken, byRules, deduce ? story(saved) : null)) return {id, sampled: false, reason: W.refusal(battle, run.trackers[saved.focal], opp)};
    if (battle.requestState === 'move') startOfTurn(battle);  // legality again for the drawn abilities and items
    battle.makeRequest(battle.requestState);
    battle.sentLogPos = battle.log.length;
    battle.sentRequests = true;
    const usernames = ['p1', 'p2'];
    for (const line of saved.stream.join('\n').split('\n')) {
      const m = /^\|player\|p([12])\|([^|]+)\|/.exec(line);
      if (m) usernames[m[1] - 1] = m[2];
    }
    run.streams[opp] = mirror(saved.stream, saved.focal, battle.sides[opp].activeRequest, maxima(battle.sides[opp]));
    const t = new SideTracker({format: FORMAT, side: opp, username: usernames[opp]});
    for (const message of run.streams[opp]) t.onLog(message);
    const waits = !run.sim.pendingSides().includes(opp);  // only we replace a fainted Pokemon: no reply to draw
    const obs = waits ? null : view(t);
    battle.sides.forEach((side, i) => { side.name = usernames[i]; });
    const trackers = [];
    trackers[saved.focal] = run.trackers[saved.focal];
    trackers[opp] = t;
    // replies.py: what each action of the opponent means
    const names = named && Array.from({length: E.nActions(9)}, (_, a) => { try { return E.actionToChoice(t, a); } catch { return null; } });
    if (look) return {id, sampled: true, obs, names, ...(team === true ? {team: W.particle(battle, opp, taken)} : {})};  // only to ask the opponent: nothing is kept
    const refused = saveWorld(id, battle, trackers, () => ({...run.snapshot(), usernames}));
    return {id, sampled: true, obs, refused, names, ...(truth && truth.why.length ? {untold: truth.why} : {}), ...(truth && truth.told && truth.told.length ? {told: truth.told} : {}), ...(team === true ? {team: W.particle(battle, opp, taken)} : {}), ...(byRules && byRules.failed ? {spliced: true} : {})};
  }
  if (op === 'hfork') {
    const saved = roots.get(root);
    const run = saved.kind === 'import'
      ? importRun(saved.stream, saved.focal, seed, new PRNG(worldSeed.map((x, i) => (x + 7919 * (i + 1)) & 0xffff)), saved.username)
      : TrackedBattle.restore(saved);
    if (saved.kind === 'import') assert.equal(saved.focal, focal);
    const battle = run.sim.battle;
    battle.prng = new PRNG(seed);
    const opp = 1 - focal;
    const sampled = resample ? W.resample(battle, run.trackers[focal], opp, new PRNG(worldSeed)) : false;
    if (saved.kind === 'import') {  // legality (disabled moves, traps) again for the drawn abilities and items
      startOfTurn(battle);
      battle.makeRequest('move');
      battle.sentLogPos = battle.log.length;
      battle.sentRequests = true;
    } else if (sampled) {  // legality again for the drawn abilities and items; the trackers keep the real requests
      startOfTurn(battle);
      const requests = battle.getRequests('move');
      battle.sides.forEach((side, i) => { side.activeRequest = requests[i]; });
    }
    const game = {run, rounds: 0, retries: [0, 0], honest: {focal, prng: new PRNG(replySeed), minrep: !!minrep}};
    const choice = W.reply(battle, run.trackers[focal], opp, probs, game.honest.prng);
    run.trackers[opp] = MUTE;
    games.set(id, game);
    if (!run.sim.choose(opp, choice)) assert(run.sim.choose(opp, 'default'), 'opponent default rejected');
    const rejected = submit(game, [{side: focal, action}], false);
    return {...hobserve(id, game), rejected, sampled, reply: choice};
  }
  // a copy of live honest fork `root` (waiting on the opponent's forced switch) that makes replacement `replacement`;
  // the copies share the battle's dice from here on
  if (op === 'branch') {
    const parent = games.get(root);
    const {focal: f, prng, minrep: m} = parent.honest;
    if (!parent.snap) {  // the opponent's own stream is not replayed: its tracker is muted, and drawn Pokemon would not fit its team
      parent.snap = parent.run.snapshot();
      parent.snap.streams[1 - f] = [];
    }
    const snap = parent.snap;
    const run = TrackedBattle.restore(snap);
    run.trackers[1 - f] = MUTE;
    const game = {run, rounds: parent.rounds + 1, retries: parent.retries.slice(), honest: {focal: f, prng: prng.clone(), minrep: m}};
    games.set(id, game);
    assert(run.sim.choose(1 - f, replacement), `replacement ${replacement} rejected`);
    return {...hobserve(id, game), rejected: false};
  }
  if (op === 'save') {
    const {run} = games.get(id);
    assert(joint(run, run.sim.pendingSides()));
    roots.set(root, run.snapshot());
    return {id};
  }
  if (op === 'drop') return {id, dropped: dropGame(id)};
  if (op === 'forget') return {id, forgotten: dropRoot(root)};
  if (op === 'new') {
    const run = new TrackedBattle(FORMAT, seed, teamSeeds.map(words => Teams.generate(FORMAT, {seed: words})));
    if (itemFix) run.trackers[focal].itemFix = true;  // only this side's view of removed items changes
    games.set(id, {run, rounds: 0, retries: [0, 0]});
    return observe(id, games.get(id));
  }
  if (op === 'fork' && roots.get(root).kind === 'pika') {
    games.set(id, {run: roots.get(root).root.fork(seed), rounds: 0, retries: [0, 0]});
  } else if (op === 'fork') {
    const run = TrackedBattle.restore(roots.get(root));
    run.sim.battle.prng = new PRNG(seed);  // resetRNG() also logs, which clears a trapped player's retry request
    games.set(id, {run, rounds: 0, retries: [0, 0]});
  }
  const game = games.get(id);
  const rejected = submit(game, choices, false);
  return {...(game.honest ? hobserve(id, game) : observe(id, game)), rejected};
}

async function main() {
  const input = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
  for await (const line of input) {
    const {op, ownTera, batch, pack, fast} = JSON.parse(line);
    let reply;
    if (op === 'hello') {
      E.setOwnTeraVisible(ownTera);
      packed = !!pack;
      pika = fast ? require('../../rust/pikanode/pika') : null;
      reply = E.fields(9);
    } else if (op === 'clear') {
      for (const id of [...roots.keys()]) dropRoot(id);
      reply = true;
    } else {
      reply = batch.map(message => {
        try {
          return handle(op, message);
        } catch (error) {
          dropGame(message.id);
          if (process.env.TRACE) console.error(error.stack);
          return {id: message.id, error: String(error)};
        }
      });
    }
    process.stdout.write(JSON.stringify(reply) + '\n');
  }
}
if (require.main === module) main().catch(error => { console.error(error); process.exitCode = 1; });
module.exports = {handle, roots, games, submit};
