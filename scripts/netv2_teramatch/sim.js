// Damage of one move in Pokémon Showdown's own simulator, all 16 rolls, no critical hit, for simcheck.py. stdin: a JSON list of cases
//   {a: {species, ability, item, level, move, tera, status, boosts}, d: {the same without move}, weather, terrain, aTera, dTera}   (aTera / dTera: that mon really Terastallizes first)
// stdout, one line a case: {a, d: {stats [hp atk def spa spd spe], types, weight}, rolls: [16], left: [16] (the damage after Focus Sash / Sturdy at full HP)}.
// Every roll is a battle of its own; the move goes through the same events as in a real turn (ModifyType, ModifyMove, TryHit, getDamage, Damage).
const {SimBattle} = require('../../fastenv/js/battle');
const cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const info = p => ({stats: [p.maxhp, p.storedStats.atk, p.storedStats.def, p.storedStats.spa, p.storedStats.spd, p.storedStats.spe], types: p.getTypes().slice(), weight: p.getWeight() / 10});
for (const c of cases) {
  const out = {rolls: [], left: []};
  for (let k = 0; k < 16; k++) {
    const team = x => [{species: x.species, ability: x.ability, item: x.item || '', moves: [x.move || 'splash'], level: x.level, teraType: x.tera || 'Normal', nature: 'Serious',
      evs: {hp: 84, atk: 84, def: 84, spa: 84, spd: 84, spe: 84}}];
    const game = new SimBattle('gen9randombattle', [1, 2, 3, 4], [team(c.a), team(c.d)]);
    game.start();
    const b = game.battle, src = b.sides[0].active[0], tgt = b.sides[1].active[0];
    if (k === 0) { out.a = info(src); out.d = info(tgt); }
    for (const [p, x] of [[src, c.a], [tgt, c.d]]) {
      if (x.status && !p.setStatus(x.status)) throw new Error('no status ' + JSON.stringify(c));
      if (x.boosts) p.setBoost(x.boosts);
    }
    if (c.weather) b.field.setWeather(c.weather, src);
    if (c.terrain) b.field.setTerrain(c.terrain, src);
    if (c.aTera) b.actions.terastallize(src);
    if (c.dTera) b.actions.terastallize(tgt);
    if (c.aTera && src.terastallized !== c.a.tera || c.dTera && tgt.terastallized !== c.d.tera) throw new Error('no Tera ' + JSON.stringify(c));
    let move = b.dex.getActiveMove(c.a.move);
    b.setActiveMove(move, src, tgt);
    b.singleEvent('ModifyType', move, null, src, tgt, move, move);
    b.singleEvent('ModifyMove', move, null, src, tgt, move, move);
    move = b.runEvent('ModifyType', src, tgt, move, move);
    move = b.runEvent('ModifyMove', src, tgt, move, move);
    move.willCrit = false; move.hit = 1;
    b.randomizer = x => Math.trunc(Math.trunc(x * (100 - k)) / 100);
    let d = 0;
    if (move.category !== 'Status' && b.singleEvent('Try', move, null, src, tgt, move) !== false && b.runEvent('TryHit', tgt, src, move)) d = +b.actions.getDamage(src, tgt, move, true) || 0;
    out.rolls.push(d);
    out.left.push(d ? +b.runEvent('Damage', tgt, src, move, d) || 0 : 0);
  }
  console.log(JSON.stringify(out));
}
