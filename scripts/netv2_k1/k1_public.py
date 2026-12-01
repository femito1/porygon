"""Public information about our team, and the opponent-facing set posterior.

The request's unrevealed moves, ability, item, tera, and EVs are not inputs here.
`inference` is imported only inside the functions that need the set library.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

PAD = 0


def norm_id(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def ident_key(ident: str) -> str:
    return re.sub(r"^(p\d)[a-c]:", r"\1:", ident)


def fingerprint(moves, ability: str, item: str, tera: str) -> tuple:
    mv = frozenset(norm_id(m) for m in moves if norm_id(m) and norm_id(m) != "struggle")
    it = norm_id(item or "")
    if it in ("none", "unknownitem", ""):
        it = ""
    return (mv, norm_id(ability or ""), it, norm_id(tera or ""))


def lead_weight(n: int, n_lead: int, lead: bool, smoothing: float = 0.01) -> float:
    """Same weights as inference.posterior."""
    if lead:
        return float(n_lead) + float(smoothing) * float(n)
    return float(n) - float(n_lead) + float(smoothing) * float(n)


def parse_details(details: str) -> tuple[str, int | None]:
    name = str(details).split(",")[0].strip()
    m = re.search(r"\bL(\d+)\b", str(details))
    return norm_id(name), (int(m.group(1)) if m else None)


@dataclass
class PublicMon:
    key: str
    species: str
    level: int | None
    moves: tuple[str, ...]
    ability: str | None
    tera: str | None
    seen: bool


@dataclass
class PublicView:
    preview: list[tuple[str, int | None]] = field(default_factory=list)
    by_key: dict[str, PublicMon] = field(default_factory=dict)


def _blank(key: str, species: str, level: int | None) -> PublicMon:
    return PublicMon(key, species, level, (), None, None, False)


def parse_public(log, role: str) -> PublicView:
    """What `role` has shown. `|poke|` order is the team order. Moves with `[from]` are skipped."""
    view = PublicView()
    moves: dict[str, list[str]] = {}
    ability: dict[str, str] = {}
    tera: dict[str, str] = {}
    seen: set[str] = set()
    species_of: dict[str, str] = {}
    level_of: dict[str, int | None] = {}
    for e in log:
        if len(e) < 3:
            continue
        kind = e[1]
        if kind == "poke" and e[2] == role and len(e) > 3:
            view.preview.append(parse_details(e[3]))
            continue
        if len(e) < 4:
            continue
        key = ident_key(e[2])
        if not key.startswith(role):
            continue
        if kind in ("switch", "drag", "replace", "detailschange"):
            species, level = parse_details(e[3])
            species_of[key] = species
            if level is not None:
                level_of[key] = level
            seen.add(key)
        elif kind == "move" and not any(str(x).startswith("[from]") for x in e[4:]):
            mid = norm_id(e[3])
            if mid and mid != "struggle" and mid not in moves.setdefault(key, []):
                moves[key].append(mid)
            seen.add(key)
        elif kind == "-ability" and key not in ability:
            ability[key] = norm_id(e[3])
        elif kind == "-terastallize":
            tera[key] = norm_id(e[3])
    for key in list(species_of) + list(moves) + list(ability) + list(tera):
        if key in view.by_key:
            continue
        view.by_key[key] = PublicMon(
            key,
            species_of.get(key, ""),
            level_of.get(key),
            tuple(moves.get(key, ())),
            ability.get(key),
            tera.get(key),
            key in seen,
        )
    return view


def has_reveal(pub: PublicMon) -> bool:
    return bool(pub.moves or pub.ability or pub.tera)


@dataclass
class TeamSlot:
    index: int
    key: str
    species: str
    level: int | None
    fainted: bool
    public: PublicMon


def public_slots(battle) -> list[TeamSlot]:
    """Team slots aligned with `|poke|`. Reads species, level, and fainted. Does not read moves or sets."""
    role = battle.player_role or "p1"
    view = parse_public(battle._replay_data, role)
    keys = list(battle.team)
    mons = list(battle.team.values())
    if not view.preview:
        # Searchlabel streams omit |poke|. Species and level are the request details.
        view.preview = [(norm_id(mon.species), mon.level) for mon in mons]
    if len(view.preview) != len(mons):
        raise RuntimeError(f"preview {len(view.preview)} != team {len(mons)}")
    out = []
    for i, (ident, mon) in enumerate(zip(keys, mons)):
        prev_sp, prev_lv = view.preview[i]
        req = norm_id(mon.species)
        if req != prev_sp:
            from porygon import inference as I
            if I.set_species(I.norm(mon.species)) != I.set_species(prev_sp):
                raise RuntimeError(f"slot {i} species {req} != preview {prev_sp}")
        key = ident_key(ident)
        pub = view.by_key.get(key) or _blank(key, prev_sp, prev_lv)
        if not pub.species:
            pub = PublicMon(key, prev_sp, pub.level or prev_lv, pub.moves, pub.ability, pub.tera, pub.seen)
        out.append(TeamSlot(i, key, prev_sp, prev_lv if prev_lv is not None else pub.level, bool(mon.fainted), pub))
    return out


def candidate_sets(species: str, level: int | None, revealed, ability, item, tera, ev, key: str, lead: bool):
    """(library species, level, sets, weights) using inference.consistent and lead_weight."""
    from porygon import inference as I
    lib = I.set_species(I.norm(species))
    lib_level, sets = I.library().get(lib, (None, []))
    use_level = int(level or lib_level or 80)
    if not sets:
        return lib, use_level, [], []
    # None means the attribute is unknown. A string, including "", is a hard constraint.
    cands = I.consistent(
        lib, use_level, sets, [norm_id(m) for m in revealed],
        None if ability is None else norm_id(ability),
        None if item is None else norm_id(item),
        key, ev, None if tera is None else norm_id(tera),
    )
    weights = [lead_weight(s.n, s.n_lead, lead, I.LEAD_SMOOTHING) for s in cands]
    return lib, use_level, cands, weights


def set_rows(cands):
    return [fingerprint(s.moves, s.ability, s.item or "", s.tera or "") for s in cands]


def draw_one_team(slots: list[TeamSlot], ev, rng) -> list:
    """One hypothesis per slot, drawn from q. `ev` is inference.evidence for our role, or None."""
    team = []
    for slot in slots:
        item = None
        lead = False
        if ev is not None:
            item = ev.item.get(slot.key)
            lead = ev.lead == slot.key
        _lib, _lv, cands, weights = candidate_sets(
            slot.species, slot.level, slot.public.moves, slot.public.ability, item, slot.public.tera,
            ev, slot.key, lead,
        )
        if not cands or float(sum(weights)) <= 0.0:
            raise RuntimeError(f"no opponent-facing sets for {slot.species}")
        team.append(rng.choices(cands, weights)[0])
    return team


def belief_move_ids(set_moves) -> list[str]:
    """Move ids taken from the hypothesis only, at most four, first occurrence kept."""
    out = []
    for m in list(set_moves)[:8]:
        mid = norm_id(m)
        if mid and mid not in out:
            out.append(mid)
        if len(out) == 4:
            break
    return out


def patch_own_slot(obs: dict, slot: int, cols: dict, *, move_ids: list[int], move_types: list[int],
                   ability: int, item: int, item_none: float, tera: int, stats: list[float]) -> None:
    """Overwrite one own slot's set features. Clears every candidate move, item, and ability column first."""
    obs["moves"][slot, :] = PAD
    obs["move_p"][slot, :] = 0.0
    obs["move_type"][slot, :] = PAD
    obs["move_num"][slot, :, :] = 0.0
    for j, (mid, mt) in enumerate(zip(move_ids, move_types)):
        obs["moves"][slot, j] = mid
        obs["move_p"][slot, j] = 1.0
        obs["move_type"][slot, j] = mt
        obs["move_num"][slot, j, 0] = 1.0
    obs["item"][slot, :] = PAD
    obs["item_p"][slot, :] = 0.0
    obs["item"][slot, 0] = item
    obs["item_p"][slot, 0] = 1.0
    obs["ability"][slot, :] = PAD
    obs["ability_p"][slot, :] = 0.0
    obs["ability"][slot, 0] = ability
    obs["ability_p"][slot, 0] = 1.0
    obs["tera"][slot] = tera
    obs["tera_p"][slot, :] = 0.0
    if 0 <= int(tera) < obs["tera_p"].shape[1]:
        obs["tera_p"][slot, int(tera)] = 1.0
    obs["stats"][slot, :] = np.asarray(stats, dtype=obs["stats"].dtype)
    row = obs["mon_num"][slot]
    row[cols["item_known"]] = 1.0
    row[cols["item_none"]] = float(item_none)
    row[cols["ability_known"]] = 1.0
    row[cols["n_moves_known"]] = len(move_ids) / 4.0


def obs_token(obs: dict) -> str:
    import hashlib
    keys = ("moves", "move_p", "move_type", "move_num", "item", "item_p", "ability", "ability_p",
            "tera", "tera_p", "stats", "mon_num")
    h = hashlib.sha1()
    for k in keys:
        h.update(np.ascontiguousarray(obs[k]).tobytes())
    return h.hexdigest()


def score_revealed(moves, ability, tera, item_known: bool) -> bool:
    """A mon enters the posterior sample once any of these is public."""
    return bool(moves or ability or tera or item_known)


def wish_heal(pending: int, hyp_max: int) -> int:
    """Heal of a pending wish under the hypothesis max HP. No pending wish heals 0."""
    return int(hyp_max) // 2 if int(pending) > 0 and int(hyp_max) > 0 else 0


def scaled_hp(amount: int, true_max: int, hyp_max: int) -> int:
    """Same fraction of max HP, at least 1 while `amount` is still up."""
    if int(amount) <= 0 or int(true_max) <= 0 or int(hyp_max) <= 0:
        return 0
    return max(1, int(round(int(amount) * int(hyp_max) / int(true_max))))


_MOVE_TRAPS = {"trapped", "ingrain", "octolock", "noretreat"}


def force_trapped_for(item: str, ability: str, types, opp_ability: str, volatiles) -> bool:
    """Gen 9 trap for one concrete opponent world. Shed Shell and Ghost are not trapped.

    Does not read the request's trapped bit. `volatiles` are public (Ingrain, Octolock,
    No Retreat, and the trapped volatile from the log).
    """
    it = norm_id(item or "")
    if it == "shedshell":
        return False
    ts = {norm_id(t) for t in types if norm_id(t) and norm_id(t) not in ("typeless", "none")}
    if "ghost" in ts:
        return False
    vols = {norm_id(v) for v in volatiles}
    if vols & _MOVE_TRAPS:
        return True
    ab = norm_id(opp_ability or "")
    me = norm_id(ability or "")
    if ab == "shadowtag" and me != "shadowtag":
        return True
    if ab == "magnetpull" and "steel" in ts:
        return True
    if ab == "arenatrap" and _grounded(me, ts, it):
        return True
    return False


def _grounded(ability: str, types: set[str], item: str) -> bool:
    if item == "ironball":
        return True
    if "flying" in types:
        return False
    if ability == "levitate":
        return False
    if item == "airballoon":
        return False
    return True
