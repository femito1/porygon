'use strict';
// The message stream the OTHER player of a sampled world would have received. Built only from the focal player's own stream and the sampled
// opposing team's request, so it holds nothing the focal player does not know or has not guessed. Research only.
const HP = /^(\d+)\/(\d+)(.*)$/;

/** Showdown's HP Percentage Mod: exact hit points as the opponent sees them. */
function percent(condition) {
  const m = HP.exec(condition);
  if (!m || Number(m[1]) === 0) return condition;
  const cur = Number(m[1]), max = Number(m[2]);
  let pct = Math.ceil(100 * cur / max);
  if (pct === 100 && cur < max) pct = 99;
  return `${pct}/100${m[3]}`;
}

/** Hit points behind a displayed percentage, about right: the final request replaces them for every living Pokemon. */
function exact(condition, max) {
  const m = HP.exec(condition);
  return m && max ? `${Math.max(1, Math.floor(Number(m[1]) * max / Number(m[2])))}/${max}${m[3]}` : condition;
}

const WITH_HP = new Map([['switch', 4], ['drag', 4], ['replace', 4], ['-damage', 3], ['-heal', 3], ['-sethp', 3]]);

/** `maxhp`: ident -> maximum HP (a fainted Pokemon's request no longer tells it). `order`: idents of the opposing team in its starting order, when known (validation only). */
function mirror(stream, focal, request, maxhp, order = null) {
  const me = `p${focal + 1}`, them = `p${2 - focal}`;
  const full = JSON.parse(JSON.stringify(request));
  let lead = null;
  const out = [];
  for (const chunk of stream) {
    const lines = [];
    for (const line of chunk.split('\n')) {
      if (line.startsWith('|request|') || line.startsWith('|error|')) continue;  // the focal player's own
      const e = line.split('|'), at = WITH_HP.get(e[1]);
      if (!lead && e[1] === 'switch' && e[2].startsWith(them)) lead = `${them}: ${e[2].slice(e[2].indexOf(':') + 2)}`;
      if (at && e[at]) e[at] = e[2].startsWith(me) ? percent(e[at]) : exact(e[at], maxhp.get(`${them}: ${e[2].slice(e[2].indexOf(':') + 2)}`));
      lines.push(e.join('|'));
    }
    if (lines.length) out.push(lines.join('\n'));
  }
  for (const p of full.side.pokemon) {  // the request at the start of the battle
    p.condition = `${maxhp.get(p.ident)}/${maxhp.get(p.ident)}`;
    p.active = p.ident === lead;
    p.terastallized = '';
    p.ability = p.baseAbility;
  }
  if (order) full.side.pokemon.sort((a, b) => order.indexOf(a.ident) - order.indexOf(b.ident));
  const start = {wait: true, side: full.side};
  return [`|request|${JSON.stringify(start)}`, ...out, `|request|${JSON.stringify(request)}`];
}

/** ident -> maximum HP of one side of a live battle. */
const maxima = side => new Map(side.pokemon.map(p => [p.fullname, p.maxhp]));

module.exports = {mirror, percent, maxima};
