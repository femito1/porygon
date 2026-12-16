const {Dex,Teams}=require('../../fastenv/js/ps'); const {complete}=require('../netv2_ledger/complete'); const dex=Dex.forFormat('gen9randombattle');
const s=(species,moves,ability,level=80)=>({name:species,species,moves,ability,item:'leftovers',level,evs:{},ivs:{},teraType:'Water'});
const T=[['blissey+chansey',[s('Blissey',['softboiled','seismictoss','stealthrock','calmmind'],'Natural Cure')],t=>t.some(x=>x.species==='Chansey')],
 ['tera blast twice',[s('Blastoise',['terablast','shellsmash','icebeam','hydropump'],'Torrent')],t=>t.some(x=>x.moves.includes('terablast')||/Ogerpon|Terapagos/.test(x.species))],
 ['wellspring: water',[s('Ogerpon-Wellspring-Tera',['ivycudgel','hornleech','uturn','swordsdance'],'Embody Aspect (Wellspring)')],t=>t.filter(x=>dex.species.get(x.species).types.includes('Water')).length>1],
 ['second Ogerpon',[s('Ogerpon-Wellspring-Tera',['ivycudgel','hornleech','uturn','swordsdance'],'Embody Aspect (Wellspring)')],t=>t.some(x=>/Ogerpon/.test(x.species))],
 ['Palafin-Hero',[s('Palafin-Hero',['jetpunch','flipturn','icepunch','bulkup'],'Zero to Hero')],t=>t.some(x=>/Palafin/.test(x.species))],
 ['Terapagos-Stellar',[s('Terapagos-Stellar',['terastarstorm','calmmind','rapidspin','earthpower'],'Teraform Zero')],t=>t.some(x=>/Terapagos|Ogerpon/.test(x.species))]];
for(const [n,seen,bad] of T){let b=0,f=0;for(let i=0;i<1500;i++){const r=complete(dex,seen,5,[i,2,3,4]);if(!r)f++;else b+=bad(r)}console.log(n,'forbidden',b,'failed',f,'of 1500')}
