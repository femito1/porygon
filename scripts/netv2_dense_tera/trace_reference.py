"""Instrument an isolated host copy for Tera-reference diagnosis; never a live host."""
from pathlib import Path
import sys

p=Path(sys.argv[1])
s=p.read_text()
anchor='  n++;\n}\n\n// --- env-side baseline bots'
assert s.count(anchor)==1
trace=r'''
  if (process.env.PORYGON_TERA_TRACE && needsAction && V['aux/aux_tera']) {
    global.__teraTraceSeen = global.__teraTraceSeen || new Set();
    for (let j=0;j<6;j++) {
      const label=V['aux/aux_tera'][n*6+j], truth=V.opp_team[n*48+j*8+7];
      const ident=[...t.oppTeam.keys()][j];
      const key=String(ident)+':'+label+':'+truth;
      if(label<0 || truth<=0 || label===truth || global.__teraTraceSeen.has(key) || global.__teraTraceSeen.size>=4) continue;
      global.__teraTraceSeen.add(key);
      const other=slot.trackers[1-side];
      console.error('TERA_TRACE '+JSON.stringify({turn:slot.battle.turn,side,ident,label,truth,dense:args.denseTeraTargets,
        tracker:[...other.team].map(([id,m])=>({id,species:m.species,teraType:m.teraType,tera:m.tera,active:m.active,ability:m.ability_})),
        request:((other.lastRequest||{}).side||{}).pokemon?.map(m=>({ident:m.ident,details:m.details,teraType:m.teraType,condition:m.condition})),
        simulator:slot.battle.battle.sides[1-side].pokemon.map(m=>({name:m.name,species:m.species.name,setTera:m.set.teraType,teraType:m.teraType,terastallized:m.terastallized,illusion:m.illusion?.name}))}));
    }
  }
'''
s=s.replace(anchor,trace+anchor)
p.write_text(s)
