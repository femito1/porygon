"""Which search plays a battle of a trial: fixed by the trial's name and the battle's number alone, so it survives a restart and can be worked out again from the arena's own list."""
import hashlib


def pick(trial: str, arms, tag: str) -> str:
    arms = sorted(arms)  # the order in which the settings are written must not matter
    return arms[int(hashlib.sha256(f"{trial} {tag}".encode()).hexdigest()[:8], 16) * len(arms) // 2 ** 32]
