"""First-person tactical features for the matched-replacement comparison."""

FEATURES = (
    "active_hp", "replacement_hp", "opponent_hp", "switch_logit_gap",
    "ko_before_action", "entry_damage", "entry_ko", "selected_move_damage",
    "selected_move_ko", "replacement_damage", "opponent_speed", "own_hazards",
    "plausible_attacks", "ko_entry_interaction",
)


def mechanics_switch(features):
    return (
        features["ko_before_action"] >= 0.75
        and features["entry_damage"] <= 0.30
        and features["entry_ko"] <= 1 / 16
        and features["own_hazards"] == 0
    )


def ko_by_opponent_move(danger, priority_difference, speed):
    import numpy as np

    first = np.where(priority_difference > 0, 1.0, np.where(priority_difference < 0, 0.0, speed))
    hit = np.divide(danger[:, 3], danger[:, 0], out=np.zeros(len(danger)), where=danger[:, 0] > 0)
    return danger[:, 2] * hit * first


def ko_before_move(danger, priority_difference, speed, plausible):
    return float(ko_by_opponent_move(danger, priority_difference, speed)[plausible].max(initial=0))


def tactical_features(layer, fields, obs, device, stay, switch, logit_gap):
    import numpy as np
    import torch

    from porygon.v2.model import batch_to_tensors
    from porygon.v2.spec import KM, MON_NUM
    from porygon.v2.tables import move_raw

    arrays = {name: np.asarray(obs[name], dtype=dtype).reshape(1, *shape)
              for name, (dtype, shape) in fields.items()}
    mons = arrays["mon_num"][0]
    active_column = MON_NUM.index("active")
    active = mons[:6, active_column].argmax()
    opponent = 6 + mons[6:, active_column].argmax()
    hp = mons[:, MON_NUM.index("hp_frac")]
    own = stay - 6
    raw = move_raw(9)
    moves = arrays["moves"][0]
    foe_moves = moves[opponent]
    priorities = raw["priority"][foe_moves] - raw["priority"][moves[active, own]]
    plausible = (
        (arrays["move_p"][0, opponent] >= 0.5)
        & np.isin(raw["category"][foe_moves], (1, 2))
    )

    with torch.inference_mode():
        output = layer(batch_to_tensors(arrays, device))
    rows = output["move_vs"][0].cpu().numpy()
    speed = float(output["speed"][0, opponent, active])
    danger = rows[opponent, :, active]
    entry = rows[opponent, :, switch]
    selected = rows[active, own, opponent - 6]
    ko_before_action = ko_before_move(danger, priorities, speed, plausible)
    entry_damage = np.max(entry[plausible, 3], initial=0)
    entry_ko = np.max(entry[plausible, 2], initial=0)
    return dict(zip(FEATURES, map(float, (
        hp[active], hp[switch], hp[opponent], np.clip(logit_gap, -12, 12) / 12,
        ko_before_action, entry_damage, entry_ko, selected[3], selected[2],
        rows[switch, :4, opponent - 6, 3].max(), speed, arrays["side_num"][0, 0, -4:].sum(),
        plausible.sum() / KM, ko_before_action * entry_damage,
    )), strict=True))
