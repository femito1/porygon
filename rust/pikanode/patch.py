"""patch.py PIKAPRO_SRC : adds to pikapro (MIT, commit bd86e07) what it lacks for search: a battle that starts from a given position.
battle.rs: Battle::resume. pikapro-server/stream.rs: Resumed, the battle stream of such a battle, which can be copied."""
import sys
from pathlib import Path

root = Path(sys.argv[1]) / "crates"


def edit(path, pairs):
    p = root / path
    s = p.read_text()
    if "porygon" in s:
        raise SystemExit(f"{path} is already patched")
    for a, b in pairs:
        assert s.count(a) == 1, (path, a, s.count(a))
        s = s.replace(a, b)
    p.write_text(s)


edit("pikapro/src/battle.rs", [
    ("    /// The format the battle is played in.\n    pub fn format(&self)", """    /// porygon: a battle in the middle of play. The teams are built as in [`Battle::new`], the leads stand in slot 0, `edit` writes the
    /// position, and the battle waits for both players' orders, or for the replacements of the fainted actives (`switch`) that end a turn.
    /// Singles only. Nothing is logged before the next choice.
    pub fn resume(
        format: Format,
        teams: [Team; 2],
        options: BattleOptions,
        switch: bool,
        edit: impl FnOnce(&mut BattleState),
    ) -> Result<Battle, TeamError> {
        let mut quiet = format.clone();
        quiet.team_preview = crate::format::TeamPreview::None;
        let mut battle = Battle::new(quiet, teams.clone(), BattleOptions { log_events: false, trace_rng: false, ..options })?;
        // The real start ran entry effects: build the teams again over its state.
        let mut state = BattleState::default();
        for (side, team) in SideId::BOTH.into_iter().zip(&teams) {
            let built = &mut state.side_mut(side).team;
            for (id, set) in team.sets.iter().enumerate() {
                build_pokemon(built.push_slot(), &format, set, id as u8, &mut battle.rng);
            }
            state.side_mut(side).active[0] = Some(0);
        }
        edit(&mut state);
        battle.state = state;
        battle.result = None;
        battle.pending = [None; 2];
        battle.faint_queue = StackVec::new();
        battle.queue = resolve::Queue::default();
        battle.active_move = None;
        battle.order = resolve::OrderState::default();
        battle.order.effect_order = 4;
        battle.move_state = resolve::MoveState::default();
        battle.masks_cache = resolve::events::Masks::NONE;
        battle.masks_cached = resolve::events::Cached::No;
        battle.masks_memo = resolve::events::MasksMemo::EMPTY;
        battle.conditions_changed();
        battle.fresh_speeds = 0;
        (battle.event_filter, battle.prefixed_filter) = resolve::events::filters(&battle);
        battle.mid_turn = switch;
        if switch {
            battle.requests = SideId::BOTH.map(|s| {
                let side = battle.state.side(s);
                if side.active[0].is_none() && side.pokemon_left() > 0 { Request::ForceSwitch { slots: [true, false] } } else { Request::Wait }
            });
        } else {
            resolve::legality(&mut battle);
            battle.requests = [Request::Move; 2];
        }
        battle.rng = options.rng();
        battle.log = EventLog::new(options.log_events);
        battle.refresh_legal();
        Ok(battle)
    }

    /// The format the battle is played in.
    pub fn format(&self)"""),
])
edit("pikapro/src/resolve/mod.rs", [
    ("/// Showdown's `endTurn`.\nfn next_turn", """/// porygon: the part of `endTurn` that decides what is disabled and who is trapped, for [`Battle::resume`].
pub(crate) fn legality(battle: &mut Battle) {
    for side in SideId::BOTH {
        let pos = Position::new(side, 0);
        volatiles::disable_moves(battle, pos);
        if battle.state.at(pos).is_some() {
            conditions::trap_pokemon_event(battle, pos);
        }
    }
    field::end_turn(battle);
}

/// Showdown's `endTurn`.
fn next_turn"""),
])
edit("pikapro-server/src/stream.rs", [
    ("/// A player's side (Showdown's `Side` before and during the battle).\n#[derive(Debug)]",
     """/// porygon: the stream of a battle that starts in the middle of play ([`Battle::resume`]); copies are independent battles.
#[derive(Clone, Debug)]
pub struct Resumed {
    game: Game,
}

impl Resumed {
    /// `battle` in `format`, between players with these names and teams.
    pub fn new(format: StreamFormat, battle: Battle, names: [&str; 2], sheets: [TeamSheet; 2]) -> Resumed {
        let mut renderer = Renderer::new(&format.format, Perspective::Omniscient).with_info(format.info.clone());
        for (p, name) in renderer.info.players.iter_mut().zip(names) {
            p.name = name.into();
        }
        renderer.nicknames = [sheets[0].nicknames(&format.format), sheets[1].nicknames(&format.format)];
        renderer.shiny = [0, 1].map(|i: usize| sheets[i].extras.iter().map(|e| e.shiny).collect());
        renderer.pokeballs = [sheets[0].pokeballs(), sheets[1].pokeballs()];
        let mut k = 0;
        let players = sheets.map(|sheet| {
            k += 1;
            Some(Player { name: names[k - 1].into(), avatar: String::new(), sets: Vec::new(), sheet })
        });
        let mut game = Game {
            format,
            clock: || 0,
            seed_text: String::new(),
            rng: BattleRng::new(battle.seed()),
            rated: None,
            strict_choices: false,
            players,
            first: None,
            renderer,
            battle: Some(battle),
            started: true,
            log: Vec::new(),
            sent_requests: true,
            sent_end: true,
            ended: false,
            winner: String::new(),
            input_log: Vec::new(),
            sides: Default::default(),
            flush: false,
        };
        game.after_resolution();
        game.sent_requests = true; // the players hold them already
        Resumed { game }
    }

    /// A copy whose future randomness comes from `seed`.
    pub fn fork(&self, seed: pikapro::Seed) -> Resumed {
        let mut out = self.clone();
        out.game.battle = self.game.battle.as_ref().map(|b| b.fork(seed));
        out
    }

    /// `battle.choose`, and what it sends to the players.
    pub fn choose(&mut self, side: SideId, input: &str, out: &mut Vec<Message>) -> Result<(), StreamError> {
        self.game.input_log.clear();
        self.game.choose(side, input, out)?;
        self.game.send_updates(out);
        Ok(())
    }

    /// Whether the battle is over.
    pub fn ended(&self) -> bool {
        self.game.ended
    }

    /// The winner's name, empty for a tie.
    pub fn winner(&self) -> &str {
        &self.game.winner
    }

    /// The battle.
    pub fn battle(&self) -> &Battle {
        self.game.battle.as_ref().expect("a resumed battle")
    }

    /// `side`'s current request, as JSON.
    pub fn request(&self, side: SideId) -> Option<&str> {
        self.game.sides[side.index()].request.as_deref()
    }

    /// Whether `side` still has to choose.
    pub fn waiting_for(&self, side: SideId) -> bool {
        let s = &self.game.sides[side.index()];
        !s.state.is_empty() && s.choice.is_none() && self.battle().request(side) != pikapro::Request::Wait
    }
}

/// A player's side (Showdown's `Side` before and during the battle).
#[derive(Clone, Debug)]"""),
    ("(`side.activeRequest`) and the choice being made (`side.choice`).\n#[derive(Debug, Default)]", "(`side.activeRequest`) and the choice being made (`side.choice`).\n#[derive(Clone, Debug, Default)]"),
    ("/// Showdown's `Battle`, as far as the stream sees it.\n#[derive(Debug)]", "/// Showdown's `Battle`, as far as the stream sees it.\n#[derive(Clone, Debug)]"),
])
edit("pikapro-server/src/lib.rs", [("pub use stream::{BattleStream, Message,", "// porygon: Resumed\npub use stream::{BattleStream, Message, Resumed,")])
