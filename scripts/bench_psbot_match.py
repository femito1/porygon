"""Run one side of a local duplicate-team match between Porygon and PSBot."""
import argparse
import asyncio
import json
import sys
from pathlib import Path


async def play(args):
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
    if args.psbot_training:
        sys.path.insert(0, str(args.psbot_training.resolve()))
        from hybrid import HybridConfig, HybridPlayer

        player = HybridPlayer(hybrid=HybridConfig(checkpoint=str(args.checkpoint.resolve()), device="cpu",
                                                  beta=0, veto_gap=None, policy_weight=1, greedy=True), **common)
        if player.policy is None or player.psbot_enabled:
            raise RuntimeError("expected the trained raw PSBot policy")
    else:
        from porygon.v2.model import load
        from porygon.v2.player import NetPlayer

        player = NetPlayer(load(args.checkpoint, "cpu"), temperature=0.5, **common)
        player.rng = np.random.default_rng(args.seed)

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

    player.ps_client._on_battle_message = observe
    player.choose_move = choose
    logged_in = asyncio.run_coroutine_threadsafe(player.ps_client.logged_in.wait(), player.ps_client.loop)
    await asyncio.wait_for(asyncio.wrap_future(logged_in), 30)
    if args.psbot_training:
        args.ready.touch(exist_ok=False)
        await player.accept_challenges(opponent, args.games)
    else:
        for _ in range(300):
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
    if args.psbot_training:
        record["random_fallbacks"] = player.counts["fallbacks"]
    print(json.dumps(record))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--psbot-training", type=Path)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.games < 2 or args.games % 2 or (args.psbot_training is None and args.seed is None):
        parser.error("use a positive even game count and supply the focal policy seed")
    asyncio.run(play(args))


if __name__ == "__main__":
    main()
