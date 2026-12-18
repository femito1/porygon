// Research-only simulator clone. Full state stays here; actors must receive encoded own-side observations only.
'use strict';
const path = require('path');
const FE = path.resolve(__dirname, '../../fastenv/js');
const {Battle} = require(path.join(FE, 'ps'));
const {SimBattle} = require(path.join(FE, 'battle'));
const {SideTracker} = require(path.join(FE, 'tracker'));

class TrackedBattle {
  constructor(format, seed, teams, start = true) {
    this.format = format;
    this.seed = seed;
    this.teams = JSON.parse(JSON.stringify(teams));
    this.streams = [[], []];
    this.trackers = [0, 1].map(side => new SideTracker({format, side}));
    this.sim = new SimBattle(format, seed, JSON.parse(JSON.stringify(teams)), {
      onLog: (s, text) => { this.streams[s].push(text); this.trackers[s].onLog(text); },
      onRequest: (s, req, json) => {
        this.streams[s].push(`|request|${json}`);
        this.trackers[s].onRequest(req);
      },
      onError: (s, text) => { this.streams[s].push(text); this.trackers[s].onError(text); },
    });
    if (start) this.sim.start();
  }

  snapshot() {
    return {format: this.format, seed: this.seed, teams: JSON.parse(JSON.stringify(this.teams)),
      state: JSON.stringify(this.sim.battle), streams: this.streams.map(x => x.slice()), ...(this.usernames ? {usernames: this.usernames} : {})};
  }

  static restore(root) {
    const out = new TrackedBattle(root.format, root.seed, root.teams, false);
    out.streams = root.streams.map(x => x.slice());
    out.usernames = root.usernames;  // a copy of the copy needs them too
    for (const s of [0, 1]) {
      if (root.usernames) out.trackers[s].username = root.usernames[s];  // streams of a real server carry the players' names
      for (const message of out.streams[s]) out.trackers[s].onLog(message);
    }
    out.sim.battle = Battle.fromJSON(root.state);
    out.sim.battle.restart((type, data) => out.sim._send(type, data));
    // Serialization omits functions: restore SimBattle's request callback, not Showdown's default sideupdate.
    for (const side of out.sim.battle.sides) {
      side.emitRequest = function (update = this.activeRequest, updated = false) {
        if (updated) update.update = true;
        this.activeRequest = update;
        out.sim.onRequest(this.n, update, JSON.stringify(update));
      };
    }
    return out;
  }
}

module.exports = {TrackedBattle};
