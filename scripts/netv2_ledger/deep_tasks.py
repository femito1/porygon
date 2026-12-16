"""Task list of DEEP-PREREG.md: `python deep_tasks.py screen` or `python deep_tasks.py confirm ARM`. One line: NAME MODULE SEED PAIRS ARGS..."""
import sys

ARMS = {"BASE": ("honest", "--import"), "D1": ("deep", "--worlds 64 --depth 1"), "D4": ("deep", "--worlds 64 --depth 4"),
        "D4R": ("deep", "--worlds 64 --depth 4 --replace"),
        "D8": ("deep", "--worlds 64 --depth 8 --mean"),
        "D8F": ("deep", "--worlds 64 --depth 8 --mean --fast")}  # D8 in the Rust simulator: the arm of the confirmation
SCREEN = ("BASE", "D1", "D4", "D4R", "D8")
PHASES = {"screen": (8268000, 64, 10), "confirm": (8268100, 100, 10)}  # first seed, shards, pairs in a shard


def task(name):
    """(module, seed, pairs, args) registered for the shard PHASE-ARM-K."""
    phase, arm, k = name.split("-")
    first, shards, pairs = PHASES[phase]
    assert 0 <= int(k) < shards
    return ARMS[arm][0], first + int(k), pairs, ARMS[arm][1].split()


if __name__ == "__main__":
    phase = sys.argv[1]
    for k in range(PHASES[phase][1]):
        for a in SCREEN if phase == "screen" else [sys.argv[2], "BASE"]:
            module, seed, pairs, args = task(f"{phase}-{a}-{k}")
            print(f"{phase}-{a}-{k} {module} {seed} {pairs} {' '.join(args)}")
