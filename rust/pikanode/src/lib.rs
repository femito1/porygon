//! Battles for search, in Node: a position exported from Showdown (position.js) is loaded into pikapro, copied with new dice and played on.
//! What the players are sent comes back as [tag, text, tag, text, ...]: "L0"/"L1" a player's log lines, "R0"/"R1" its request, "E0"/"E1" an error.
use napi::{Error, Result};
use napi_derive::napi;
use pikapro::state::*;
use pikapro::{Battle, BattleOptions, Seed};
use pikapro_data::{Dex, MoveId, Stat, Type, TypeSet};
use pikapro_protocol::unpack_team;
use pikapro_server::json::Json;
use pikapro_server::{format, Message, Resumed};
use std::collections::HashMap;

type R<T> = std::result::Result<T, String>;

fn num(j: &Json, k: &str) -> f64 {
    match j.get(k) {
        Some(Json::Number(x)) => *x,
        _ => 0.0,
    }
}
fn flag(j: &Json, k: &str) -> bool {
    matches!(j.get(k), Some(Json::Bool(true)))
}
fn text<'a>(j: &'a Json, k: &str) -> &'a str {
    j.get(k).and_then(Json::as_str).unwrap_or("")
}
fn list<'a>(j: &'a Json, k: &str) -> &'a [Json] {
    j.get(k).and_then(Json::as_array).map_or(&[], |v| v.as_slice())
}
fn move_id(dex: &Dex, name: &str) -> R<MoveId> {
    dex.move_by_name(name).ok_or_else(|| format!("move {name}"))
}
fn types(v: &[Json]) -> R<TypeSet> {
    let t: Vec<Type> = v.iter().map(|x| x.as_str().and_then(Type::from_name).ok_or("type".to_string())).collect::<R<_>>()?;
    match t[..] {
        [a] => Ok(TypeSet::mono(a)),
        [a, b] => Ok(TypeSet::dual(a, b)),
        _ => Err("number of types".into()),
    }
}

fn volatile(dex: &Dex, me: SideId, m: &mut PokemonState, v: &Json) -> R<()> {
    use Volatiles as V;
    let foe = me.foe();
    let (d, mv) = (num(v, "duration") as u8, text(v, "move"));
    let by = (foe, num(v, "source") as u8);
    let spot = Position::new(foe, 0);
    let c = &mut m.volatile_counters;
    let bit = match text(v, "id") {
        "substitute" => { c.substitute_hp_halves = (2.0 * num(v, "hp")) as u16; V::SUBSTITUTE }
        "confusion" => { c.confusion = num(v, "time") as u8; V::CONFUSION }
        "leechseed" => { c.leech_seed_slot = spot; V::LEECH_SEED }
        "taunt" => { c.taunt = d; V::TAUNT }
        "encore" => { c.encore = d; c.encore_move = move_id(dex, mv)?; V::ENCORE }
        "disable" => { c.disable = d; c.disable_move = move_id(dex, mv)?; V::DISABLE }
        "yawn" => { c.yawn = d; c.yawn_source = spot; V::YAWN }
        "focusenergy" => V::FOCUS_ENERGY,
        "aquaring" => V::AQUA_RING,
        "ingrain" => V::INGRAIN,
        "magnetrise" => { c.magnet_rise = d; V::MAGNET_RISE }
        "curse" => V::CURSE,
        "saltcure" => V::SALT_CURE,
        "tarshot" => V::TAR_SHOT,
        "glaiverush" => V::GLAIVE_RUSH,
        "charge" => V::CHARGE,
        "torment" => V::TORMENT,
        "healblock" => { c.heal_block = d; V::HEAL_BLOCK }
        "throatchop" => { c.throat_chop = d; V::THROAT_CHOP }
        "noretreat" => V::NO_RETREAT,
        "octolock" => { c.octolock_by = by; V::OCTOLOCK }
        "syrupbomb" => { c.syrup_bomb = d; c.syrup_bomb_by = by; V::SYRUP_BOMB }
        "gastroacid" => V::GASTRO_ACID,
        "smackdown" => V::SMACK_DOWN,
        "trapped" => { c.trapped_by = if flag(v, "self") { (me, 0) } else { by }; V::TRAPPED }
        "mustrecharge" => { c.must_recharge = d; V::MUST_RECHARGE }
        "flashfire" => V::FLASH_FIRE,
        "destinybond" => V::DESTINY_BOND,
        "minimize" => V::MINIMIZE,
        "defensecurl" => V::DEFENSE_CURL,
        "attract" => { c.attract_by = by; V::ATTRACT }
        "imprison" => V::IMPRISON,
        "powertrick" => V::POWER_TRICK,
        "dragoncheer" => { c.dragon_cheer_dragon = flag(v, "hasDragonType"); V::DRAGON_CHEER }
        "perishsong" => { c.perish_song = d; V::PERISH_SONG }
        id @ ("protosynthesis" | "quarkdrive") => {
            c.paradox_stat = ["atk", "def", "spa", "spd", "spe"].iter().position(|s| *s == text(v, "bestStat")).ok_or("best stat")? as u8;
            c.paradox_booster = flag(v, "fromBooster");
            if id == "quarkdrive" { V::QUARK_DRIVE } else { V::PROTOSYNTHESIS }
        }
        "stockpile" => {
            c.stockpile_layers = num(v, "layers") as u8;
            c.stockpile_def = num(v, "def") as i8;
            c.stockpile_spd = num(v, "spd") as i8;
            V::STOCKPILE
        }
        "partiallytrapped" => {
            c.partially_trapped = d;
            c.partially_trapped_move = move_id(dex, mv)?;
            c.partially_trapped_by = by;
            c.bound_divisor = num(v, "boundDivisor") as u8;
            V::PARTIALLY_TRAPPED
        }
        "choicelock" => { c.choice_lock = move_id(dex, mv)?; V::CHOICE_LOCK }
        "stall" => { m.protect_counter = num(v, "counter").log(3.0).round() as u8; m.stall_turns = d; V::STALL }
        "unburden" => V::UNBURDEN,
        "truant" => V::TRUANT,
        "lockedmove" => { c.locked_move = d; c.locked_true_duration = num(v, "trueDuration") as u8; c.locked_move_id = move_id(dex, mv)?; V::LOCKED_MOVE }
        "twoturnmove" => {
            c.two_turn = d;
            c.charge_move = move_id(dex, mv)?;
            c.charging = num(v, "charging") as u8;
            c.charge_target_loc = num(v, "targetLoc") as i8;
            V::TWO_TURN_MOVE | V::CHARGING
        }
        other => return Err(format!("volatile {other}")),
    };
    m.volatiles.set(bit);
    Ok(())
}

fn pokemon(dex: &Dex, side: SideId, m: &mut PokemonState, j: &Json, active: bool) -> R<()> {
    let stats = |k: &str, hp: u16| -> R<pikapro_data::Stats<u16>> {
        let v = list(j, k);
        if v.len() != 5 { return Err("stats".into()); }
        let mut s = pikapro_data::Stats::splat(0u16);
        s[Stat::Hp] = hp;
        for (st, x) in [Stat::Atk, Stat::Def, Stat::SpA, Stat::SpD, Stat::Spe].into_iter().zip(v) {
            if let Json::Number(x) = x { s[st] = *x as u16; }
        }
        Ok(s)
    };
    // the team was built from the base species; a forme that ends on switching out (Meteor Minior, Gulping Cramorant, Hangry Morpeko) goes on top of it
    let species = dex.species_by_name(text(j, "species")).ok_or("species")?;
    if dex.species_by_name(text(j, "baseSpecies")).ok_or("base species")? != m.species { return Err(format!("forme {}", text(j, "baseSpecies"))); }
    m.set_species = dex.species_by_name(text(j, "setSpecies")).ok_or("set species")?;
    m.forme_regression = flag(j, "regression").then_some(m.set_species);  // fainting gives it back its set's species
    let temporary = species != m.species;
    if temporary { m.change_species(dex, species); } else { m.set_stats = stats("setStats", num(j, "maxhp") as u16)?; }  // the engine's set_stats are the base species'
    m.stats = stats("stats", num(j, "maxhp") as u16)?;
    m.hp = num(j, "hp") as u16;
    m.ability = dex.ability_by_name(text(j, "ability")).ok_or("ability")?;
    m.base_ability = dex.ability_by_name(text(j, "baseAbility")).ok_or("base ability")?;
    m.item = match text(j, "item") { "" => None, x => Some(dex.item_by_name(x).ok_or("item")?) };
    m.last_item = match text(j, "lastItem") { "" => None, x => Some(dex.item_by_name(x).ok_or("last item")?) };
    m.ate_berry = flag(j, "ateBerry");
    m.tera_type = Type::from_name(text(j, "teraType")).ok_or("tera type")?;
    m.terastallized = flag(j, "terastallized");
    m.types = m.tera_types().unwrap_or(if temporary { dex.species(species).types } else { m.base_types });
    m.status = match text(j, "status") {
        "" | "fnt" => Status::None,
        "brn" => Status::Burn,
        "frz" => Status::Freeze { turns: 0 },
        "par" => Status::Paralysis,
        "psn" => Status::Poison,
        "tox" => Status::Toxic { counter: num(j, "stage") as u8 },
        "slp" => Status::Sleep { turns: num(j, "sleep") as u8 },
        s => return Err(format!("status {s}")),
    };
    m.sleep_source_ally = flag(j, "sleepAlly");
    m.sword_boost = flag(j, "swordBoost");
    m.shield_boost = flag(j, "shieldBoost");
    m.syrup_triggered = flag(j, "syrupTriggered");
    m.hero_message_displayed = flag(j, "heroMessageDisplayed");
    m.bond_triggered = flag(j, "bondTriggered");
    m.record.times_attacked = num(j, "timesAttacked") as u8;
    let moves = list(j, "moves");
    if moves.len() != m.moves.len() { return Err("number of moves".into()); }
    for (slot, x) in m.moves.iter_mut().zip(moves) {
        slot.id = move_id(dex, text(x, "id"))?;
        slot.pp = num(x, "pp") as u8;
        slot.max_pp = num(x, "maxpp") as u8;
    }
    m.speed = num(j, "speed") as i32;
    if !active { return Ok(()); }
    let b: Vec<i8> = list(j, "boosts").iter().map(|x| if let Json::Number(x) = x { *x as i8 } else { 0 }).collect();
    m.boosts = Boosts { atk: b[0], def: b[1], spa: b[2], spd: b[3], spe: b[4], accuracy: b[5], evasion: b[6] };
    m.active_turns = num(j, "activeTurns") as u16;
    m.active_move_actions = num(j, "activeMoveActions") as u8;
    m.volatile_counters.settled = !flag(j, "newlySwitched");
    m.volatile_counters.ability_order = 1 + side.index() as u16;
    m.volatile_counters.item_order = if m.item.is_some() { 3 + side.index() as u16 } else { 0 };
    if !text(j, "lastMove").is_empty() {
        let id = move_id(dex, text(j, "lastMove"))?;
        m.last_move = Some(id);
        m.last_move_target = Some(dex.move_(id).target);
        m.volatile_counters.last_move_used = Some((id, dex.move_(id).ty));
    }
    let a = &mut m.volatile_counters.ability_state;
    if let Some(s) = j.get("abilityState") {
        a.unnerved = flag(s, "unnerved");
        a.fallen = num(s, "fallen") as u8;
        a.busted = flag(s, "busted");
        a.slow_start = if text(s, "berry").is_empty() { num(s, "counter") as u8 } else { 0 };
        a.seek = flag(s, "seek");
        if !text(s, "berry").is_empty() {
            a.cud_chew_berry = Some(dex.item_by_name(text(s, "berry")).ok_or("berry")?);
            a.cud_chew_counter = num(s, "berryCounter") as u8;
        }
        a.type_changed = flag(s, "typeChanged");
        a.gluttony = flag(s, "gluttony");
        a.embodied = flag(s, "embodied");
        a.choice_lock = match text(s, "choiceLock") { "" => None, x => Some(move_id(dex, x)?) };
    }
    let result = |k: &str| match text(j, k) {
        "true" => MoveResult::Succeeded, "false" => MoveResult::Failed, "null" => MoveResult::Null, _ => MoveResult::Undefined,
    };
    m.volatile_counters.move_last_turn = result("lastResult");
    m.volatile_counters.move_this_turn = result("thisResult");
    if !list(j, "types").is_empty() {
        let t = types(list(j, "types"))?;
        m.volatile_counters.types = Some(t);
        if !m.terastallized { m.types = t; }
    }
    let shown = types(list(j, "apparentType"))?;
    m.volatile_counters.tera_apparent = m.terastallized && shown == TypeSet::mono(m.tera_type);
    m.volatile_counters.apparent_types = (!m.volatile_counters.tera_apparent && shown != dex.species(species).types).then_some(shown);
    m.volatile_counters.added_type = Type::from_name(text(j, "addedType"));
    for v in list(j, "volatiles") { volatile(dex, side, m, v)?; }
    Ok(())
}

fn position(dex: &Dex, s: &mut BattleState, j: &Json) -> R<()> {
    s.turn = num(j, "turn") as u16;
    for (side, js) in SideId::BOTH.into_iter().zip(list(j, "sides")) {
        let own = s.side_mut(side);
        let team = list(js, "pokemon");
        if team.len() != own.team.len() { return Err("team size".into()); }
        for (i, (m, jm)) in own.team.iter_mut().zip(team).enumerate() {
            pokemon(dex, side, m, jm, i == 0 && num(jm, "hp") > 0.0)?;
        }
        if own.team[0].hp == 0 { own.active[0] = None; }
        own.total_fainted = num(js, "totalFainted") as u8;  // a revived Pokemon's faint still counts
        own.fainted_this_turn = flag(js, "faintedThisTurn");
        own.fainted_last_turn = flag(js, "faintedLastTurn");
        if !flag(js, "canTera") { own.gimmicks_used.insert(pikapro::Gimmick::Terastallize); }
        for c in list(js, "conditions") {
            use SideCondition as C;
            let (d, l) = (num(c, "duration") as u8, (num(c, "layers") as u8).max(1));
            let (k, x) = match text(c, "id") {
                "reflect" => (C::Reflect, d),
                "lightscreen" => (C::LightScreen, d),
                "auroraveil" => (C::AuroraVeil, d),
                "tailwind" => (C::Tailwind, d),
                "safeguard" => (C::Safeguard, d),
                "mist" => (C::Mist, d),
                "stealthrock" => (C::StealthRock, 1),
                "spikes" => (C::Spikes, l),
                "toxicspikes" => (C::ToxicSpikes, l),
                "stickyweb" => (C::StickyWeb, 1),
                other => return Err(format!("side condition {other}")),
            };
            *own.conditions.turns_mut(k) = x;
            own.conditions.order.push(k);
        }
        for c in list(js, "slot") {
            let source = num(c, "source") as u8;
            let by = if flag(c, "foe") { side.foe() } else { side };
            let k = match text(c, "id") {
                "wish" => {
                    own.conditions.slots[0].wish = Wish {
                        starting_turn: num(c, "startingTurn") as u16, hp: num(c, "hp") as u16,
                        wisher: own.team[source as usize].species, wisher_id: source,
                    };
                    SlotCondition::Wish
                }
                "healingwish" => SlotCondition::HealingWish,
                "lunardance" => SlotCondition::LunarDance,
                "futuremove" => {
                    own.future_moves[0] = Some(FutureMove {
                        move_id: move_id(dex, text(c, "move"))?, source_side: by, source_id: source, ending_turn: num(c, "endingTurn") as u16,
                    });
                    SlotCondition::FutureMove
                }
                other => return Err(format!("slot condition {other}")),
            };
            own.conditions.slots[0].order.push(k);
        }
    }
    let f = j.get("field").ok_or("field")?;
    s.field.weather = match text(f, "weather") {
        "" => None,
        "sunnyday" => Some(Weather::Sun),
        "raindance" => Some(Weather::Rain),
        "sandstorm" => Some(Weather::Sand),
        "snowscape" => Some(Weather::Snow),
        "desolateland" => Some(Weather::HarshSun),
        "primordialsea" => Some(Weather::HeavyRain),
        "deltastream" => Some(Weather::StrongWinds),
        other => return Err(format!("weather {other}")),
    };
    s.field.weather_turns = num(f, "weatherTurns") as u8;
    s.field.terrain = match text(f, "terrain") {
        "" => None,
        "electricterrain" => Some(Terrain::Electric),
        "grassyterrain" => Some(Terrain::Grassy),
        "mistyterrain" => Some(Terrain::Misty),
        "psychicterrain" => Some(Terrain::Psychic),
        other => return Err(format!("terrain {other}")),
    };
    s.field.terrain_turns = num(f, "terrainTurns") as u8;
    for p in list(f, "pseudo") {
        let d = num(p, "duration") as u8;
        let (slot, k) = match text(p, "id") {
            "trickroom" => (&mut s.field.trick_room_turns, PseudoWeather::TrickRoom),
            "gravity" => (&mut s.field.gravity_turns, PseudoWeather::Gravity),
            "magicroom" => (&mut s.field.magic_room_turns, PseudoWeather::MagicRoom),
            "wonderroom" => (&mut s.field.wonder_room_turns, PseudoWeather::WonderRoom),
            "fairylock" => (&mut s.field.fairy_lock_turns, PseudoWeather::FairyLock),
            other => return Err(format!("field {other}")),
        };
        *slot = d;
        s.field.pseudo_order.push(k);
    }
    Ok(())
}

fn load(text_: &str) -> R<Resumed> {
    let j = Json::parse(text_)?;
    let format = format::resolve("gen9randombattle").ok_or("format")?;
    let sides = list(&j, "sides");
    if sides.len() != 2 { return Err("two sides".into()); }
    let sheet = |i: usize| unpack_team(text(&sides[i], "team"), &format.format).map_err(|e| format!("team: {e}"));
    let sheets = [sheet(0)?, sheet(1)?];
    let names = [text(&sides[0], "name"), text(&sides[1], "name")];
    let teams = [sheets[0].team.clone(), sheets[1].team.clone()];
    let mut status = Ok(());
    let battle = Battle::resume(format.format.clone(), teams, BattleOptions::new(Seed::fast(1)), flag(&j, "switch"), |s| {
        status = position(format.format.dex, s, &j);
    }).map_err(|e| format!("battle: {e}"))?;
    status?;
    Ok(Resumed::new(format, battle, names, sheets))
}

/// Split an update into the two players' lines, as Showdown's server does.
fn messages(out: Vec<Message>) -> Vec<String> {
    let mut r = Vec::with_capacity(2 * out.len() + 2);
    for m in out {
        match m {
            Message::Update(data) => {
                let mut p = [String::with_capacity(data.len()), String::with_capacity(data.len())];
                let add = |p: &mut [String; 2], i: usize, l: &str| { if !p[i].is_empty() { p[i].push('\n'); } p[i].push_str(l); };
                let mut lines = data.split('\n');
                while let Some(l) = lines.next() {
                    if let Some(k) = l.strip_prefix("|split|p") {
                        let who = usize::from(k != "1");
                        let (secret, shared) = (lines.next().unwrap_or(""), lines.next().unwrap_or(""));
                        if !secret.is_empty() { add(&mut p, who, secret); }
                        if !shared.is_empty() { add(&mut p, 1 - who, shared); }
                    } else {
                        add(&mut p, 0, l);
                        add(&mut p, 1, l);
                    }
                }
                let [a, b] = p;
                r.extend(["L0".to_string(), a, "L1".to_string(), b]);
            }
            Message::SideUpdate { side, data } => match data.strip_prefix("|request|") {
                Some(json) => r.extend([format!("R{}", side.index()), json.to_string()]),
                None => r.extend([format!("E{}", side.index()), data]),
            },
            _ => {}
        }
    }
    r
}

#[napi]
#[derive(Default)]
pub struct Sim {
    games: HashMap<u32, Resumed>,
    next: u32,
}

#[napi]
impl Sim {
    #[napi(constructor)]
    pub fn new() -> Self {
        Sim::default()
    }
    fn add(&mut self, g: Resumed) -> u32 {
        self.next += 1;
        self.games.insert(self.next, g);
        self.next
    }
    fn at(&self, id: u32) -> Result<&Resumed> {
        self.games.get(&id).ok_or_else(|| Error::from_reason("no such battle"))
    }
    /// A battle from position.js's JSON. Throws what it cannot represent.
    #[napi]
    pub fn load(&mut self, position: String) -> Result<u32> {
        let g = load(&position).map_err(Error::from_reason)?;
        Ok(self.add(g))
    }
    /// A copy with Showdown's Gen 5 random numbers from `seed` (four 16-bit words).
    #[napi]
    pub fn fork(&mut self, id: u32, seed: Vec<u32>) -> Result<u32> {
        let s: [u32; 4] = seed.try_into().map_err(|_| Error::from_reason("seed"))?;
        let g = self.at(id)?.fork(Seed::ShowdownGen5(s.map(|x| x as u16)));
        Ok(self.add(g))
    }
    #[napi]
    pub fn drop(&mut self, id: u32) -> bool {
        self.games.remove(&id).is_some()
    }
    #[napi]
    pub fn choose(&mut self, id: u32, side: u32, choice: String) -> Result<Vec<String>> {
        let g = self.games.get_mut(&id).ok_or_else(|| Error::from_reason("no such battle"))?;
        let mut out = Vec::new();
        g.choose(SideId::BOTH[side as usize], &choice, &mut out).map_err(|e| Error::from_reason(e.to_string()))?;
        Ok(messages(out))
    }
    #[napi]
    pub fn request(&self, id: u32, side: u32) -> Result<Option<String>> {
        Ok(self.at(id)?.request(SideId::BOTH[side as usize]).map(String::from))
    }
    /// Bit 0 / 1: player 1 / 2 still has to choose; 4: over, and then 8 / 16: player 1 / 2 won.
    #[napi]
    pub fn status(&self, id: u32) -> Result<u32> {
        let g = self.at(id)?;
        if g.ended() {
            return Ok(4 + g.battle().result().and_then(|r| r.winner).map_or(0, |w| 8 << w.index()));
        }
        Ok(SideId::BOTH.iter().map(|s| u32::from(g.waiting_for(*s)) << s.index()).sum())
    }
    #[napi]
    pub fn turn(&self, id: u32) -> Result<u32> {
        Ok(u32::from(self.at(id)?.battle().turn()))
    }
}
