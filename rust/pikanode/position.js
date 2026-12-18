// Showdown battle (at two move requests, or at the replacements after a faint at the end of a turn) -> the JSON that pikanode's Sim.load reads.
// Throws on anything the loader has no place for. `Teams` is Showdown's.
'use strict';
const STATS = ['atk', 'def', 'spa', 'spd', 'spe'];
const KNOWN = {  // volatile -> what is copied besides id and duration
  substitute: ['hp'], confusion: ['time'], encore: ['move'], disable: ['move'], dragoncheer: ['hasDragonType'], protosynthesis: ['bestStat', 'fromBooster'],
  quarkdrive: ['bestStat', 'fromBooster'], stockpile: ['layers', 'def', 'spd'], partiallytrapped: ['boundDivisor'], choicelock: ['move'], stall: ['counter'],
  lockedmove: ['move', 'trueDuration'], twoturnmove: ['move'],
};

function position(battle, Teams) {
  const wants = battle.requestState;
  if (wants !== 'move' && wants !== 'switch') throw new Error('no request');
  if (battle.queue.list.length) throw new Error('mid-turn');
  const index = p => p.side.pokemon.indexOf(p);
  const sides = battle.sides.map(side => {
    const foe = side.foe;
    const pokemon = side.pokemon.map((p, i) => {
      if (p.transformed) throw new Error('transformed');
      const active = i === 0 && !p.fainted;
      const out = {species: p.species.name, baseSpecies: p.baseSpecies.name, setSpecies: battle.dex.species.get(p.set.species).name, regression: !!p.formeRegression, maxhp: p.baseMaxhp, hp: p.fainted ? 0 : p.hp, setStats: STATS.map(s => p.baseStoredStats[s]), stats: STATS.map(s => p.storedStats[s]),
        ability: p.ability, baseAbility: p.baseAbility, item: p.item, lastItem: p.lastItem || '', ateBerry: !!p.ateBerry, teraType: p.teraType,
        terastallized: !!p.terastallized, status: p.status, stage: p.statusState.stage || 0, sleep: p.statusState.time || 0,
        sleepAlly: !!(p.statusState.source && p.statusState.source.isAlly && p.statusState.source.isAlly(p)), speed: p.speed, swordBoost: !!p.swordBoost, shieldBoost: !!p.shieldBoost,
        syrupTriggered: !!p.syrupTriggered, heroMessageDisplayed: !!p.heroMessageDisplayed, bondTriggered: !!p.bondTriggered, timesAttacked: p.timesAttacked || 0,
        moves: p.moveSlots.map(m => ({id: m.id, pp: m.pp, maxpp: m.maxpp}))};
      if (p.maxhp !== p.baseMaxhp) throw new Error('changed maximum HP');
      if (!active) return out;
      if (p.illusion) throw new Error('illusion');
      const changed = !p.terastallized && p.types.join() !== p.baseSpecies.types.join() && p.types.join() !== p.species.types.join();
      const a = p.abilityState;
      Object.assign(out, {boosts: ['atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion'].map(s => p.boosts[s]), activeTurns: p.activeTurns, activeMoveActions: p.activeMoveActions,
        newlySwitched: !!p.newlySwitched, lastMove: p.lastMove ? p.lastMove.id : '', types: changed ? p.types : [], addedType: p.addedType || '', apparentType: p.apparentType.split('/'),
        abilityState: {unnerved: !!a.unnerved, fallen: a.fallen || 0, busted: !!a.busted, counter: a.counter || 0, typeChanged: !!(a.protean || a.libero), gluttony: !!a.gluttony,
          embodied: !!a.embodied, choiceLock: a.choiceLock || '', seek: !!a.seek, berry: a.berry ? a.berry.id : '', berryCounter: a.berry ? a.counter : 0},
        lastResult: p.moveLastTurnResult === undefined ? '' : String(p.moveLastTurnResult), thisResult: p.moveThisTurnResult === undefined ? '' : String(p.moveThisTurnResult),
        volatiles: Object.entries(p.volatiles).filter(([id]) => id !== 'trapper' && !(p.volatiles['twoturnmove'] && p.volatiles['twoturnmove'].move === id)).map(([id, st]) => {  // a charging move's own volatile goes with twoturnmove; trapper only marks who traps
          const v = {id, duration: st.duration || 0, source: st.source && st.source.side === foe ? index(st.source) : 0, self: st.source === p};
          for (const k of KNOWN[id] || []) if (st[k] !== undefined) v[k] = st[k];
          if (id === 'partiallytrapped') v.move = st.sourceEffect.id;
          if ((KNOWN[id] || []).includes('move') && !v.move) throw new Error(`${id} without its move`);
          if (id === 'twoturnmove') { const own = p.volatiles[st.move]; v.charging = own && own.duration || 0; v.targetLoc = own && own.targetLoc || 0; }
          return v;
        })});
      return out;
    });
    const slot = Object.entries(side.slotConditions[0]).map(([id, st]) => ({id, source: index(st.source), foe: st.source.side === foe, startingTurn: st.startingTurn || 0, hp: Math.floor(st.hp || 0),
      endingTurn: st.endingTurn || 0, move: st.move || ''}));
    return {name: side.name, team: Teams.pack(side.pokemon.map(p => ({...p.set, name: p.name, species: p.baseSpecies.name, ability: p.set.ability, gender: p.gender || 'N', level: p.level, teraType: p.teraType,
      moves: p.moveSlots.map(m => m.id)}))), pokemon, canTera: !!side.active[0].canTerastallize || (side.active[0].fainted && side.pokemon.some(p => p.canTerastallize)), totalFainted: side.totalFainted, faintedThisTurn: !!side.faintedThisTurn, faintedLastTurn: !!side.faintedLastTurn, slot,
      conditions: Object.entries(side.sideConditions).map(([id, st]) => ({id, duration: st.duration || 0, layers: st.layers || 1}))};
  });
  const f = battle.field;
  return JSON.stringify({turn: battle.turn, switch: wants === 'switch', sides, field: {weather: f.weather, weatherTurns: f.weatherState.duration || 0, terrain: f.terrain,
    terrainTurns: f.terrainState.duration || 0, pseudo: Object.entries(f.pseudoWeather).filter(([id]) => !id.endsWith('mod') && !id.endsWith('clause')).map(([id, st]) => ({id, duration: st.duration || 0}))}});
}

module.exports = {position};
