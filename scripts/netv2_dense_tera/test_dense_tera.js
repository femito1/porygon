const assert = require('assert');
const path = require('path');

const E2 = require(path.resolve(__dirname, '../../fastenv/js/encoder_v2.js'));
const S = require(path.resolve(__dirname, '../../fastenv/js/tables/spec_v2.json'));
const {loadGen} = require(path.resolve(__dirname, '../../fastenv/js/tracker.js'));

const TYPE_ID = new Map(S.TYPES.map((t, i) => [t, i + 1]));

function makeMon(species, {item = 'leftovers', abilityP = 'intimidate', teraType = null, active = false, moves = []} = {}) {
  const mm = new Map();
  for (const m of moves) mm.set(m, {id: m, e: {typeName: 'NORMAL'}, currentPp: 16, maxPp: 16});
  return {
    species,
    level: 100,
    item,
    abilityP,
    teraType,
    tera: teraType !== null,
    active,
    hpFraction: 1,
    fainted: false,
    status: null,
    boosts: {atk: 0, def: 0, spa: 0, spd: 0, spe: 0, accuracy: 0, evasion: 0},
    effects: new Set(),
    weight: 50,
    types: ['NORMAL'],
    tempTypes: [],
    type1: 'NORMAL',
    type2: null,
    possibleAbilities: [abilityP],
    baseStats: [80, 80, 80, 80, 80, 80],
    baseStatsP: [80, 80, 80, 80, 80, 80],
    stats: {},
    v2key: null,
    v2view: null,
    movesMap() { return mm; },
  };
}

function makeTracker(gen, teamEntries, oppEntries, lastRequest = null) {
  return {
    gen,
    G: loadGen(gen),
    team: new Map(teamEntries),
    oppTeam: new Map(oppEntries),
    lastRequest,
    wait: true,
    activePokemon: null,
    sideConds: new Map(),
    oppSideConds: new Map(),
    turn: 1,
    weather: new Map(),
    fields: new Map(),
    canTera: false,
    usedTera: false,
    oppUsedTera: false,
    trapped: false,
    availableMoves: [],
    availableSwitches: [],
    activeRequest: null,
    forceSwitch: false,
  };
}

// 1. Default OFF + getter/setter
assert.strictEqual(E2.denseTeraTargets(), false);
E2.setDenseTeraTargets(true);
assert.strictEqual(E2.denseTeraTargets(), true);
E2.setDenseTeraTargets(false);
assert.strictEqual(E2.denseTeraTargets(), false);

// 2. Flag-off identity vs hidden labels + preserve public/post-Tera
{
  const t = makeTracker(
    9,
    [['p1: Pikachu', makeMon('pikachu', {active: true})]],
    [['p2: Garchomp', makeMon('garchomp', {active: true})], ['p2: Rotom', makeMon('rotomwash')]],
    {side: {pokemon: [{ident: 'p2: Garchomp', teraType: 'Bug'}, {ident: 'p2: Rotom', teraType: 'Bug'}]}},
  );
  const opp = makeTracker(
    9,
    [
      ['p2: Garchomp', makeMon('garchomp', {teraType: 'WATER', active: true})],
      ['p2: Rotom', makeMon('rotomwash', {teraType: null})],
    ],
    [],
    {side: {pokemon: [{ident: 'p2: Garchomp', teraType: 'Water'}, {ident: 'p2: Rotom', teraType: 'Steel'}]}},
  );
  const outOff = E2.allocate(E2.auxFields(9), 1);
  E2.setDenseTeraTargets(false);
  E2.encodeAux(t, opp, null, outOff, 0);
  assert.strictEqual(outOff.aux_tera[0], TYPE_ID.get('water'));
  assert.strictEqual(outOff.aux_tera[1], -1);

  const outOn = E2.allocate(E2.auxFields(9), 1);
  E2.setDenseTeraTargets(true);
  E2.encodeAux(t, opp, null, outOn, 0);
  assert.strictEqual(outOn.aux_tera[0], TYPE_ID.get('water'));  // matching public/post-Tera preserved
  assert.strictEqual(outOn.aux_tera[1], TYPE_ID.get('steel'));  // hidden filled from opp private request
}

// 2b. Stale tracker Poison/Dark regression: False->Poison, True->Dark, other aux/obs unchanged
{
  const t = makeTracker(9, [['p1: Pikachu', makeMon('pikachu', {active: true})]], [['p2: Zapdos', makeMon('zapdosgalar', {active: true})]]);
  const opp = makeTracker(
    9,
    [['p2: Zapdos', makeMon('zapdosgalar', {teraType: 'POISON', active: true, moves: ['thunderouskick']})]],
    [],
    {side: {pokemon: [{ident: 'p2: Zapdos', teraType: 'Dark'}]}},
  );
  const outOff = E2.allocate(E2.auxFields(9), 1);
  E2.setDenseTeraTargets(false);
  E2.encodeAux(t, opp, null, outOff, 0);

  const outOn = E2.allocate(E2.auxFields(9), 1);
  E2.setDenseTeraTargets(true);
  E2.encodeAux(t, opp, null, outOn, 0);

  assert.strictEqual(outOff.aux_tera[0], TYPE_ID.get('poison'));
  assert.strictEqual(outOn.aux_tera[0], TYPE_ID.get('dark'));
  for (const [k] of E2.auxFields(9)) {
    if (k !== 'aux_tera') assert.deepStrictEqual(outOff[k], outOn[k], `aux field ${k} changed`);
  }
}

// 3. Missing or invalid private request keeps existing fallback
{
  const t = makeTracker(9, [], [['p2: Rotom', makeMon('rotomwash', {active: true})]]);
  const oppNoReq = makeTracker(9, [['p2: Rotom', makeMon('rotomwash')]], [], null);
  const oppNoTera = makeTracker(9, [['p2: Rotom', makeMon('rotomwash')]], [], {side: {pokemon: [{ident: 'p2: Rotom'}]}});
  const oppInvalidFallback = makeTracker(9, [['p2: Rotom', makeMon('rotomwash', {teraType: 'WATER'})]], [], {side: {pokemon: [{ident: 'p2: Rotom', teraType: 'NotAType'}]}});
  const oppNoReqFallback = makeTracker(9, [['p2: Rotom', makeMon('rotomwash', {teraType: 'WATER'})]], [], null);
  E2.setDenseTeraTargets(true);
  const a1 = E2.allocate(E2.auxFields(9), 1);
  const a2 = E2.allocate(E2.auxFields(9), 1);
  const a3 = E2.allocate(E2.auxFields(9), 1);
  const a4 = E2.allocate(E2.auxFields(9), 1);
  E2.encodeAux(t, oppNoReq, null, a1, 0);
  E2.encodeAux(t, oppNoTera, null, a2, 0);
  E2.encodeAux(t, oppInvalidFallback, null, a3, 0);
  E2.encodeAux(t, oppNoReqFallback, null, a4, 0);
  assert.strictEqual(a1.aux_tera[0], -1);
  assert.strictEqual(a2.aux_tera[0], -1);
  assert.strictEqual(a3.aux_tera[0], TYPE_ID.get('water'));
  assert.strictEqual(a4.aux_tera[0], TYPE_ID.get('water'));
}

// 4. Reordered request and team
{
  const t = makeTracker(9, [], [
    ['p2: Zapdos', makeMon('zapdos', {active: true})],
    ['p2: Garchomp', makeMon('garchomp')],
    ['p2: Heatran', makeMon('heatran')],
  ]);
  const opp = makeTracker(
    9,
    [
      ['p2: Heatran', makeMon('heatran')],
      ['p2: Zapdos', makeMon('zapdos')],
      ['p2: Garchomp', makeMon('garchomp')],
    ],
    [],
    {side: {pokemon: [
      {ident: 'p2: Garchomp', teraType: 'Ground'},
      {ident: 'p2: Heatran', teraType: 'Grass'},
      {ident: 'p2: Zapdos', teraType: 'Electric'},
    ]}},
  );
  E2.setDenseTeraTargets(true);
  const out = E2.allocate(E2.auxFields(9), 1);
  E2.encodeAux(t, opp, null, out, 0);
  assert.strictEqual(out.aux_tera[0], TYPE_ID.get('electric'));
  assert.strictEqual(out.aux_tera[1], TYPE_ID.get('ground'));
  assert.strictEqual(out.aux_tera[2], TYPE_ID.get('grass'));
}

// 5. Species fallback: unambiguous vs ambiguous
{
  const t = makeTracker(9, [], [
    ['p2: FakeZoroark', makeMon('zoroark', {active: true})],
    ['p2: FakeRotom', makeMon('rotomwash')],
  ]);
  const opp = makeTracker(
    9,
    [
      ['p2: TrueZoroark', makeMon('zoroark')],
      ['p2: RotomOne', makeMon('rotomwash')],
      ['p2: RotomTwo', makeMon('rotomwash')],
    ],
    [],
    {side: {pokemon: [
      {ident: 'p2: TrueZoroark', teraType: 'Dark'},
      {ident: 'p2: RotomOne', teraType: 'Steel'},
      {ident: 'p2: RotomTwo', teraType: 'Fairy'},
    ]}},
  );
  E2.setDenseTeraTargets(true);
  const out = E2.allocate(E2.auxFields(9), 1);
  E2.encodeAux(t, opp, null, out, 0);
  assert.strictEqual(out.aux_tera[0], TYPE_ID.get('dark'));
  assert.strictEqual(out.aux_tera[1], -1);
}

// 6. Gen 4 unchanged
{
  const t = makeTracker(4, [], [['p2: Tyranitar', makeMon('tyranitar', {active: true})]]);
  const opp = makeTracker(
    4,
    [['p2: Tyranitar', makeMon('tyranitar')]],
    [],
    {side: {pokemon: [{ident: 'p2: Tyranitar', teraType: 'Rock'}]}},
  );
  const outOff = E2.allocate(E2.auxFields(4), 1);
  const outOn = E2.allocate(E2.auxFields(4), 1);
  E2.setDenseTeraTargets(false);
  E2.encodeAux(t, opp, null, outOff, 0);
  E2.setDenseTeraTargets(true);
  E2.encodeAux(t, opp, null, outOn, 0);
  assert.strictEqual(outOff.aux_tera[0], -1);
  assert.strictEqual(outOn.aux_tera[0], -1);
}

// 7. Policy-observation invariance: encodeFields is byte-identical regardless of setDenseTeraTargets
{
  const t = makeTracker(
    9,
    [['p1: Pikachu', makeMon('pikachu', {active: true})]],
    [['p2: Garchomp', makeMon('garchomp', {active: true})]],
    {side: {pokemon: [{ident: 'p1: Pikachu', teraType: 'Water'}]}},
  );
  const obsOff = E2.allocate(E2.fields(9), 1);
  const obsOn = E2.allocate(E2.fields(9), 1);
  E2.setDenseTeraTargets(false);
  E2.encodeFields(t, obsOff, 0);
  E2.setDenseTeraTargets(true);
  E2.encodeFields(t, obsOn, 0);
  for (const [k] of E2.fields(9)) {
    assert.deepStrictEqual(obsOff[k], obsOn[k], `obs field ${k} changed`);
  }
}

E2.setDenseTeraTargets(false);
console.log('test_dense_tera.js: ALL PASSED');
