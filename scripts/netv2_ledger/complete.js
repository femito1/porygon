'use strict';
// The unseen rest of a random-battle team, drawn by Showdown's own generator: the Pokemon already seen are put first, with the sets given, and the generator goes on from there. So the rest obeys every rule
// of a real team (types, shared weaknesses, level 100, incompatible partners, one hazard setter ...). The search until now took Pokemon of other random teams and only avoided the same species twice.
const {Teams, toID} = require('../../fastenv/js/ps');

const FORMAT = 'gen9randombattle';

/** `seen`: complete sets (species, moves as ids, ability, item, level ...). Returns `count` sets, or null if the generator could not take all seen Pokemon (the caller falls back). */
function complete(dex, given, count, seed) {
  const g = Teams.getGenerator(FORMAT, seed);
  const seen = given.map(s => {  // as the generator would have made them: the forme before Terastallization, a natural ability, the labels that its rules read
    let sp = dex.species.get(s.species);
    if (typeof sp.battleOnly === 'string') sp = dex.species.get(sp.battleOnly);
    const natural = Object.values(sp.abilities);
    return {...s, species: sp.name, speciesId: sp.id, ability: natural.includes(s.ability) ? s.ability : natural[0], role: s.moves.includes('terablast') ? 'Tera Blast user' : ''};
  });
  const base = s => dex.species.get(s.species).baseSpecies;
  const waiting = seen.slice(), done = [];
  let forced = null;
  const {sampleNoReplace, sample, randomSet} = g;
  g.sampleNoReplace = function (list) {
    if (waiting.length && list.includes(base(waiting[0]))) {
      forced = waiting.shift();
      for (let i = list.length - 1; i >= 0; i--) if (list[i] === base(forced)) list.splice(i, 1);
      return base(forced);
    }
    return sampleNoReplace.call(this, list);
  };
  g.sample = function (list) {
    if (forced && !done.includes(forced)) {  // the forme of the Pokemon just put in
      done.push(forced);
      const want = toID(forced.species);
      return list.find(x => toID(x) === want) || list.find(x => dex.species.get(x).baseSpecies === base(forced));
    }
    return sample.call(this, list);
  };
  g.randomSet = function (species, ...rest) {
    if (forced && base(forced) === species.baseSpecies) {
      const set = structuredClone(forced);
      forced = null;
      return set;
    }
    forced = null;
    return randomSet.call(this, species, ...rest);
  };
  let team;
  try { team = g.getTeam(); } catch { return null; }
  const names = new Set(seen.map(base));
  const fresh = team.filter(s => !names.has(base(s)));
  return !waiting.length && team.length === 6 && fresh.length === 6 - seen.length && fresh.length >= count ? fresh.slice(0, count) : null;
}

/** As before: Pokemon of other random teams. */
function splice(dex, seen, count, rnd) {
  const taken = new Set(seen.map(s => dex.species.get(s.species).baseSpecies)), fresh = [];
  while (fresh.length < count) {
    for (const set of Teams.generate(FORMAT, {seed: [0, 1, 2, 3].map(() => Math.floor(rnd() * 0x10000))})) {
      const b = dex.species.get(set.species).baseSpecies;
      if (fresh.length < count && !taken.has(b)) { taken.add(b); fresh.push(set); }
    }
  }
  return fresh;
}

module.exports = {complete, splice};
