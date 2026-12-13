"""Require the full fixed pilot and summarize paired continuation contrasts by original battle."""
import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path


def interval(samples):
    n = len(samples)
    mean = statistics.mean(samples) if n else None
    radius = 1.96 * statistics.stdev(samples) / math.sqrt(n) if n > 1 else None
    return mean, [mean - radius, mean + radius] if radius is not None else None


def heldout_deltas(outcomes):
    """Select with each half, score the chosen candidate against raw on the other."""
    split = len(outcomes[0]) // 2
    first = [statistics.mean(row[:split]) for row in outcomes]
    second = [statistics.mean(row[split:]) for row in outcomes]
    pick_first = max(range(len(first)), key=first.__getitem__)
    pick_second = max(range(len(second)), key=second.__getitem__)
    return second[pick_first] - second[0], first[pick_second] - first[0]


def audit(rows):
    if len(rows) < 2 or rows[0]["kind"] != "config" or rows[-1]["kind"] != "end":
        raise ValueError("missing config or terminal record")
    config, end = rows[0], rows[-1]
    proposal = config.get("proposal", "logit")
    if proposal not in ("logit", "lookahead2", "headroom", "opening-modal", "mixed-lookahead"):
        raise ValueError("unknown action proposal")
    lookahead = proposal == "lookahead2"
    headroom = proposal == "headroom"
    opening = proposal == "opening-modal"
    mixed = proposal == "mixed-lookahead"
    turns = (1,) if opening else (5,) if lookahead or headroom or mixed else (5, 10, 15)
    if tuple(config.get("turns", turns)) != turns:
        raise ValueError("turn schedule differs from the proposal design")
    if config["games"] < 1 or config["replicates"] < 1:
        raise ValueError("nonpositive game or replicate count")
    if headroom and config["replicates"] % 2:
        raise ValueError("headroom requires two equal seed panels")
    games = set(range(config["games"]))
    replicates = range(config["replicates"])
    originals, roots, continuations = {}, {}, {}
    for row in rows[1:-1]:
        kind = row["kind"]
        if kind == "root":
            key = (row["game"], row["turn"])
            if key in roots or key[0] not in games or key[1] not in turns or key[0] in originals:
                raise ValueError(f"unexpected or late root {key}")
            if ([choice["side"] for choice in row["choices"]] != [0, 1]
                    or row["alternate"] == row["choices"][0]["action"]):
                raise ValueError(f"invalid root action contrast {key}")
            if lookahead and (type(row.get("fallback")) is not bool or (row["fallback"] and row["alternate"] is not None)):
                raise ValueError(f"invalid search fallback {key}")
            if mixed:
                support = {int(a): p for a, p in row["support"].items()}
                incumbent = row["choices"][0]["action"]
                legal_ids = {*range(10), *range(22, 26)}
                if (incumbent not in support or not set(support) <= legal_ids or row["raw"] not in legal_ids
                        or type(row["fallback"]) is not bool or not all(0 < p <= 1 for p in support.values())
                        or not math.isclose(sum(support.values()), 1.0, abs_tol=1e-12)
                        or not set(row["mixed_actions"]) <= support.keys()
                        or not set(row["opponent_actions"]) <= legal_ids
                        or len(row["mixed_actions"]) != len(replicates) or len(row["opponent_actions"]) != len(replicates)
                        or ((incumbent == row["raw"] or row["fallback"]) and len(support) != 1)):
                    raise ValueError(f"invalid mixed gate {key}")
            if headroom or opening:
                candidates = row.get("candidates", [])
                opponent = row.get("opponent_actions", [])
                legal_ids = {*range(10), *range(22, 26)}
                if (not 1 <= len(candidates) <= 4 or candidates[0] != row["choices"][0]["action"]
                        or len(set(candidates)) != len(candidates) or not set(candidates) <= legal_ids
                        or len(opponent) != len(replicates) or not set(opponent) <= legal_ids):
                    raise ValueError(f"invalid headroom candidates or opponent orders {key}")
                if opening:
                    forecast = row["forecast"]
                    reason = forecast["reason"]
                    values = forecast.get("values")
                    evaluated = reason in ("override", "margin")
                    if (reason not in ("override", "margin", "no_set", "move_menu")
                            or len(candidates) != (2 if reason == "override" else 1)
                            or evaluated != (values is not None)
                            or (evaluated and (not set(candidates) <= set(range(6, 10))
                                               or len(values) != 2 or not all(0 <= x <= 1 for x in values)
                                               or (values[1] - values[0] >= 0.025) != (reason == "override")))):
                        raise ValueError(f"invalid modal forecast {key}")
            roots[key] = row
            continue
        if "error" in row or not row.get("terminal") or row.get("truncated") or row.get("winner") not in ("p1", "p2", ""):
            raise ValueError(f"incomplete trajectory {row}")
        records = {"original": originals, "continuation": continuations}[kind]
        if row["id"] in records:
            raise ValueError(f"duplicate {kind} {row['id']}")
        records[row["id"]] = row

    def arms(root, rep):
        if mixed:
            return range(2) if root["mixed_actions"][rep] != root["choices"][0]["action"] else range(0)
        count = len(root["candidates"]) if headroom or opening else 2 if root["alternate"] is not None else 1
        return range(count) if count > 1 else range(0)

    expected = {f"{game}:{turn}:{replicate}:{arm}" for (game, turn), r in roots.items()
                for replicate in replicates for arm in arms(r, replicate)}
    if (games != originals.keys() or expected != continuations.keys()
            or end["failures"] or end["games"] != len(games) or end["branches"] != len(expected)):
        raise ValueError("trajectory IDs or counts differ from the fixed design")

    def score(game):
        return {"p1": 1.0, "p2": 0.0, "": 0.5}[game["winner"]]

    counts = {turn: Counter() for turn in turns}
    by_turn = {turn: [] for turn in turns}
    panel_scores = []
    for game_id, game in originals.items():
        missing = [turn for turn in turns if (game_id, turn) not in roots]
        if missing != game["missing_turns"]:
            raise ValueError(f"incorrect missing root list for game {game_id}")
        for turn in turns:
            root = roots.get((game_id, turn))
            if root is not None and game["turn"] < turn:
                raise ValueError(f"root after terminal turn for game {game_id}")
            if root is None:
                counts[turn]["ended_before_turn" if game["turn"] < turn else "no_joint_request"] += 1
                if opening or mixed:
                    by_turn[turn].append(0.0)
            elif mixed:
                incumbent = root["choices"][0]["action"]
                seen_seeds = set()
                effects = []
                for rep in replicates:
                    other = root["mixed_actions"][rep]
                    if incumbent == other:
                        effects.append(0.0)
                        continue
                    a, b = (continuations[f"{game_id}:{turn}:{rep}:{arm}"] for arm in (0, 1))
                    seed = a["root_seed"]
                    if (len(seed) != 4 or any(type(w) is not int or not 0 <= w < 65536 for w in seed)
                            or tuple(seed) in seen_seeds or seed != b["root_seed"]):
                        raise ValueError(f"invalid mixed continuation seed {a['id']}")
                    seen_seeds.add(tuple(seed))
                    foe = {"side": 1, "action": root["opponent_actions"][rep]}
                    if a["root_choices"] != [{"side": 0, "action": incumbent}, foe] or b["root_choices"] != [
                            {"side": 0, "action": other}, foe]:
                        raise ValueError(f"invalid mixed continuation choices {a['id']}")
                    effects.append(score(b) - score(a))
                counts[turn]["changed_roots" if seen_seeds else "same_action"] += 1
                counts[turn]["changed_replicates"] += len(seen_seeds)
                counts[turn]["fallbacks"] += root["fallback"]
                by_turn[turn].append(statistics.mean(effects))
            elif headroom or opening:
                candidates = root["candidates"]
                reason = root["forecast"]["reason"] if opening else "contrasts" if len(candidates) > 1 else "one_legal_action"
                counts[turn][reason] += 1
                deltas = (0.0, 0.0)
                if len(candidates) > 1:
                    outcomes = [[] for _ in candidates]
                    seen_seeds = set()
                    for rep in replicates:
                        seed = None
                        for arm, candidate in enumerate(candidates):
                            rec = continuations[f"{game_id}:{turn}:{rep}:{arm}"]
                            if arm == 0:
                                seed = rec.get("root_seed")
                                if (not isinstance(seed, list) or len(seed) != 4
                                        or any(type(w) is not int or not 0 <= w < 65536 for w in seed)
                                        or tuple(seed) in seen_seeds):
                                    raise ValueError(f"invalid or repeated headroom seed {rec['id']}")
                                seen_seeds.add(tuple(seed))
                            if (rec.get("root_seed") != seed or rec.get("root_choices") != [{"side": 0, "action": candidate},
                                                                  {"side": 1, "action": root["opponent_actions"][rep]}]):
                                raise ValueError(f"unpaired headroom branch {rec['id']}")
                            outcomes[arm].append(score(rec))
                    if opening:
                        by_turn[turn].append(statistics.mean(b - a for a, b in zip(*outcomes, strict=True)))
                        continue
                    deltas = heldout_deltas(outcomes)
                panel_scores.append(deltas)
                by_turn[turn].append(statistics.mean(deltas))
            elif root["alternate"] is None:
                counts[turn]["same_action" if lookahead else "one_legal_action"] += 1
            else:
                prefix = f"{game_id}:{turn}"
                delta = statistics.mean(
                    score(continuations[f"{prefix}:{replicate}:1"]) - score(continuations[f"{prefix}:{replicate}:0"])
                    for replicate in replicates
                )
                by_turn[turn].append(delta)
                counts[turn]["contrasts"] += 1

    results = {}
    for turn, deltas in by_turn.items():
        override_mean = statistics.mean(deltas) if lookahead and deltas else None
        if lookahead:
            deltas = deltas + [0.0] * counts[turn]["same_action"]
        mean, ci = interval(deltas)
        results[turn] = {"counts": dict(counts[turn]), "original_games": len(games),
                         "alternate_minus_baseline": mean, "normal_ci95": ci}
        if lookahead:
            results[turn].update(eligible_roots=len(deltas), fallback_roots=sum(r["fallback"] for r in roots.values()),
                                 override_only_delta=override_mean)
        if headroom:
            results[turn].update(eligible_roots=len(deltas), split_deltas=[interval(list(x)) for x in zip(*panel_scores)],
                                 root_mean_sd=statistics.stdev(deltas) if len(deltas) > 1 else None)
        if opening or mixed:
            results[turn]["root_mean_sd"] = statistics.stdev(deltas) if len(deltas) > 1 else None
    root_traps = [key for key, record in continuations.items() if record.get("root_traps")]
    return {"status": "COMPLETE", "original_games": len(games), "continuations": len(expected),
            "by_turn": results, "rejections": sum(r["rejections"] for r in (*originals.values(), *continuations.values())),
            "root_trap_trajectories": len(root_traps),
            "roots_with_traps": len({key.rsplit(":", 2)[0] for key in root_traps})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    with args.records.open() as records:
        print(json.dumps(audit([json.loads(line) for line in records]), indent=2))


if __name__ == "__main__":
    main()
