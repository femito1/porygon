"""Run one side of a local duplicate-team match between Porygon and PSBot."""
import argparse
import asyncio
from collections import Counter
from contextlib import ExitStack
import inspect
import json
import sys
from pathlib import Path


async def play(args, resources):
    import numpy as np
    from poke_env import AccountConfiguration, ServerConfiguration

    username, opponent = ("psbotraw", "porygonraw") if args.psbot_training else ("porygonraw", "psbotraw")
    server = f"127.0.0.1:{args.port}"
    common = dict(
        account_configuration=AccountConfiguration(username, None),
        server_configuration=ServerConfiguration(f"ws://{server}/showdown/websocket", f"http://{server}/action.php?"),
        battle_format="gen9randombattle",
        max_concurrent_battles=1,
    )
    search = Counter()
    fallbacks = 0
    if args.psbot_training:
        sys.path.insert(0, str(args.psbot_training.resolve()))
        from hybrid import HybridConfig, HybridPlayer

        cfg = HybridConfig(checkpoint=str(args.checkpoint.resolve()), device="cpu",
                           beta=0, veto_gap=None, policy_weight=1, greedy=True)
        if args.app_net:
            from search_player import search_player

            player = search_player()(hybrid=cfg, mode="net", **common)
        elif args.search_iters is None:
            player = HybridPlayer(hybrid=cfg, **common)
        else:
            from foulplay_bridge import FoulPlayBridge
            from search_player import search_player

            trace = resources.enter_context(args.search_trace.open("x"))

            def search_decision(rec):
                asked = rec["asked"]
                completed = rec["search"] is not None
                search["asked"] += asked
                search["completed"] += completed
                search["changed"] += completed and rec["played"] != rec["net"]
                search["wrong_budget"] += completed and rec["iterations_per_world"] != args.search_iters
                keys = ("battle", "turn", "rqid", "legal", "net", "search", "played", "source", "asked", "reason",
                        "ms", "iterations_per_world", "worlds")
                print(json.dumps({key: rec.get(key) for key in keys}), file=trace, flush=True)

            bridge = FoulPlayBridge(helpers=1, search_ms=100, timeout=15)
            resources.callback(bridge.close)
            bridge.start(timeout=90)
            player = search_player()(hybrid=cfg, mode="mix-veto", bridge=bridge, search_ms=100, deadline=15,
                                     search_more={"iterations": args.search_iters}, on_decision=search_decision, **common)
        if player.policy is None or player.psbot_enabled:
            raise RuntimeError("expected the trained PSBot policy without the legacy heuristic")
    else:
        from poke_env.player import Player
        from porygon.v2.model import load
        from porygon.v2.player import NetPlayer

        player = NetPlayer(load(args.checkpoint, "cpu"), temperature=0.5, **common)
        player.rng = np.random.default_rng(args.seed)
        random_move = Player.choose_random_singles_move

        def counted_random_move(battle):  # every random move ends here: the player's own and poke-env's when an order does not convert
            nonlocal fallbacks
            fallbacks += 1
            return random_move(battle)

        Player.choose_random_singles_move = staticmethod(counted_random_move)

    invalid_choices = unavailable_choices = decisions = 0
    handle_battle = player.ps_client._on_battle_message
    choose_move = player.choose_move

    async def observe(messages):
        nonlocal invalid_choices, unavailable_choices
        for fields in messages:
            if len(fields) > 2 and fields[1] == "error":
                invalid_choices += fields[2].startswith("[Invalid choice]")
                unavailable_choices += fields[2].startswith("[Unavailable choice]")
        await handle_battle(messages)

    def choose(battle):
        nonlocal decisions
        decisions += 1
        return choose_move(battle)

    async def choose_async(battle):
        return await choose(battle)

    player.ps_client._on_battle_message = observe
    player.choose_move = choose_async if inspect.iscoroutinefunction(choose_move) else choose
    logged_in = asyncio.run_coroutine_threadsafe(player.ps_client.logged_in.wait(), player.ps_client.loop)
    await asyncio.wait_for(asyncio.wrap_future(logged_in), 120)
    if args.psbot_training:
        args.ready.touch(exist_ok=False)
        await player.accept_challenges(opponent, args.games)
    else:
        for _ in range(3000):  # PSBot may take 90 s for its search helpers and up to 120 s to log in
            if args.ready.exists():
                break
            await asyncio.sleep(0.1)
        else:
            raise RuntimeError("PSBot did not log into the local server")
        await player.send_challenges(opponent, args.games)

    if player.n_finished_battles != args.games:
        raise RuntimeError(f"expected {args.games} finished battles, got {player.n_finished_battles}")
    record = {"player": username, "games": player.n_finished_battles, "wins": player.n_won_battles,
              "losses": player.n_lost_battles, "ties": player.n_tied_battles, "policy_decisions": decisions,
              "invalid_choices": invalid_choices, "unavailable_choices": unavailable_choices}
    record["random_fallbacks"] = fallbacks
    if args.psbot_training:
        record["random_fallbacks"] = player.counts["fallbacks"]
        if args.app_net or args.search_iters is not None:
            record["random_fallbacks"] += player.search_totals["exceptions"]
        if args.search_iters is not None:
            record["search"] = dict(search)
    print(json.dumps(record))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--psbot-training", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--search-iters", type=int, help="PSBot mix-veto iterations per world")
    parser.add_argument("--search-trace", type=Path)
    parser.add_argument("--app-net", action="store_true", help="use the PSBot app policy without search")
    args = parser.parse_args()
    if args.games < 2 or args.games % 2 or (args.psbot_training is None and args.seed is None):
        parser.error("use a positive even game count and supply the focal policy seed")
    if (args.search_iters is None) != (args.search_trace is None):
        parser.error("provide --search-iters and --search-trace together")
    if args.app_net and (args.psbot_training is None or args.search_iters is not None):
        parser.error("app net mode requires its upstream app directory and no search options")
    if args.search_iters is not None and (args.search_iters < 1 or args.psbot_training is None):
        parser.error("PSBot search requires positive iterations and its upstream app directory")
    with ExitStack() as resources:
        asyncio.run(play(args, resources))


if __name__ == "__main__":
    main()
