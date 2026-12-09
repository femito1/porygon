"""Exercise the production websocket parser and the root replay on one pinned fixture."""
import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
from poke_env.environment import SinglesEnv

from scripts.fastenv.vendor.data_replay import choice_action, split_chunk
from scripts.netv2_early_turn.search_proposal import action_map, make_proposal_player, propose, replay


async def check(player, root):
    tag = "battle-gen9randombattle-1"
    seed = 8264830
    sent = []
    live_request = player._handle_battle_request
    final = False

    async def send(message, room):
        assert room == tag
        sent.append(message.removeprefix("/choose "))

    async def request(battle, maybe_default_order=False):
        if final:
            await live_request(battle, maybe_default_order)
        elif not (battle.wait or battle.teampreview) and sum(SinglesEnv.get_action_mask(battle)) > 1:
            player._weather_first_seen(battle)

    player.ps_client.send_message = send
    player._handle_battle_request = request
    player.rng.seed(seed)
    player.np_rng = np.random.default_rng(seed)
    try:
        for i, chunk in enumerate(root["stream"]):
            final = i == len(root["stream"]) - 1
            body = split_chunk(chunk)
            if i == 0:
                body.insert(0, ["", "init", "battle"])
            await player._handle_battle_message([[">" + tag], *body])
        assert len(sent) == 1 and player.stats["searched"] == 1 and not player.stats["fallbacks"]
        live = player.battles[tag]
        raw_action = player.raw_action
        live_action, _, default = choice_action(sent[0], live._last_request, live)
        assert live_action >= 0 and not default
        replayed, decision = replay(root["stream"], player, "replay-map")
        mapped = action_map(root["choices"], replayed, decision)
        raw, searched, fallback = await propose(player, root, "replay-proposal", seed)
        assert (raw, searched, fallback) == (mapped[raw_action], mapped[live_action], False)
        assert player.stats["searched"] == 2
        print(json.dumps({"status": "LIVE-REPLAY-PASS", "turn": live.turn, "raw": raw, "proposal": searched}))
    finally:
        await player.la_pool.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--leaf-device", default="cpu")
    args = parser.parse_args()
    asyncio.run(check(make_proposal_player(args.checkpoint, args.leaf_device), json.loads(args.fixture.read_text())))


if __name__ == "__main__":
    main()
