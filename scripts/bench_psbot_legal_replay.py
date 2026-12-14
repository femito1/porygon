"""Replay PSBot's released first-person battle fixture through its raw checkpoint offline."""
import argparse
import asyncio
import gzip
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_root", type=Path, help="PSBot v1.0 training checkout")
    parser.add_argument("checkpoint", type=Path, help="released raw policy checkpoint")
    parser.add_argument("--app-policy", action="store_true", help="use the search app's policy path with search off")
    parser.add_argument("--orders", type=Path, help="write ordered choices for a cross-runtime comparison")
    args = parser.parse_args()
    root = args.training_root.resolve()
    sys.path.insert(0, str(root))

    from hybrid import HybridConfig, HybridPlayer
    from poke_env import AccountConfiguration

    if args.app_policy:
        from search_player import search_player

        player_type = search_player()
        options = {"mode": "net"}
    else:
        player_type = HybridPlayer
        options = {}

    with gzip.open(root / "tests/fixtures/foulplay_bridge_replay.jsonl.gz", "rt") as stream:
        games = [json.loads(line) for line in stream]

    results = []
    orders = []
    for game in games:
        player = player_type(
            hybrid=HybridConfig(checkpoint=str(args.checkpoint.resolve()), device="cpu", beta=0,
                                veto_gap=None, policy_weight=1, greedy=True),
            account_configuration=AccountConfiguration(game["user"], None),
            battle_format="gen9randombattle", start_listening=False, log_level=50, **options,
        )

        async def no_send(*_args, **_kwargs):
            return None

        player.ps_client.send_message = no_send
        decisions = []
        choose_move = player.choose_move

        async def checked(battle, choose_move=choose_move, player=player):
            order = await choose_move(battle)
            mask = player.assembler.create_action_mask(battle, list(battle.team.values()))
            action = player.assembler.map_order_to_index(order, battle)
            if order is None or not mask[action]:
                raise AssertionError((battle.battle_tag, action, getattr(order, "message", None)))
            decisions.append(order.message)
            return order

        player.choose_move = checked

        async def replay(player=player, game=game):
            for step in game["steps"]:
                await player.ps_client._handle_message(">" + game["room"] + "\n" + step["data"])

        asyncio.run_coroutine_threadsafe(replay(), player.ps_client.loop).result(timeout=60)
        if not decisions or len(decisions) != player.counts["decisions"] or player.counts["fallbacks"]:
            raise AssertionError((game["name"], len(decisions), player.counts))
        if args.app_policy and player.search_totals["exceptions"]:
            raise AssertionError((game["name"], player.search_totals))
        results.append({"battle": game["name"], "legal_decisions": len(decisions)})
        if args.orders:
            orders.append({"battle": game["name"], "orders": decisions})
    if args.orders:
        with args.orders.open("x") as stream:
            for row in orders:
                print(json.dumps(row), file=stream)

    print(json.dumps({"games": len(results), "legal_decisions": sum(r["legal_decisions"] for r in results),
                      "random_fallbacks": 0, "results": results}, indent=2))


if __name__ == "__main__":
    main()
