"""Replay one player's transcript and use the production Lookahead2 proposal."""
import asyncio
from contextlib import contextmanager

import numpy as np
from poke_env import AccountConfiguration
from poke_env.environment import SinglesEnv

from scripts.fastenv.vendor.data_replay import StreamReplayer, choice_action, split_chunk


def replay(stream, player, tag):
    replayed = StreamReplayer(player.username, 9, tag)
    decision = None
    for chunk in stream:
        current = replayed.feed(split_chunk(chunk))
        if current is not None:
            decision = current
            if current.n_legal > 1:
                player._weather_first_seen(replayed.battle)
    if decision is None or replayed.battle.turn != 5 or decision.turn != 5 or decision.kind != "turn":
        raise ValueError("transcript does not end at a turn-five move request")
    return replayed.battle, decision


def action_map(choices, battle, decision):
    """Translate simulator action IDs through Showdown commands into poke-env IDs."""
    mapped = {}
    for simulator_id, command in choices:
        action, _, default = choice_action(command, decision.request, battle)
        if default or action < 0 or action in mapped:
            raise ValueError(f"ambiguous Showdown choice {command!r} for action {simulator_id}")
        mapped[action] = simulator_id
    if set(mapped) != set(np.flatnonzero(decision.mask)):
        raise ValueError(f"root mask mismatch: simulator {sorted(mapped)}, replay {np.flatnonzero(decision.mask)}")
    return mapped


async def propose(player, root, tag, seed):
    player.rng.seed(seed)
    player.np_rng = np.random.default_rng(seed)
    failures = player.stats["fallbacks"]
    try:
        battle, decision = replay(root["stream"], player, tag)
        mapped = action_map(root["choices"], battle, decision)
        player.raw_action = None
        order = await player.choose_move(battle)
        action = int(SinglesEnv.order_to_action(order, battle))
        return mapped[player.raw_action], mapped[action], player.stats["fallbacks"] > failures
    finally:
        player.weather_seen.pop(tag, None)
        player.last_action.pop(tag, None)


def make_proposal_player(checkpoint, leaf_device):
    from porygon.lookahead2 import LookaheadPlayer
    from porygon.v2.model import load

    class ProposalPlayer(LookaheadPlayer):
        def net_move(self, probs):
            self.raw_action = super().net_move(probs)
            return self.raw_action

    root_net = load(checkpoint, "cpu")
    leaf_net = root_net if leaf_device == "cpu" else load(checkpoint, leaf_device)
    return ProposalPlayer(root_net, leaf_net=leaf_net, margin=0.0025, worlds=8, workers=2,
                          temperature=0.5, battle_format="gen9randombattle", start_listening=False,
                          account_configuration=AccountConfiguration("p1", None))


@contextmanager
def proposal_runner(checkpoint, leaf_device):
    player = make_proposal_player(checkpoint, leaf_device)
    with asyncio.Runner() as runner:
        try:
            yield lambda root, tag, seed: runner.run(propose(player, root, tag, seed))
        finally:
            runner.run(player.la_pool.close())
