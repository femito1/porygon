"""Task list of DEEP-PREREG.md: `python deep_tasks.py screen` or `python deep_tasks.py confirm ARM`. One line: NAME MODULE SEED PAIRS ARGS..."""
import sys

ARMS = {"BASE": ("honest", "--import"), "D1": ("deep", "--worlds 64 --depth 1"), "D4": ("deep", "--worlds 64 --depth 4"),
        "D4R": ("deep", "--worlds 64 --depth 4 --replace"),
        "D8": ("deep", "--worlds 64 --depth 8 --mean"),
        "D8F": ("deep", "--worlds 64 --depth 8 --mean --fast")}  # D8 in the Rust simulator: the arm of the confirmation
FOE = "--worlds 64 --depth 8 --mean --fast --foe-depth 4 --foe-net ../P3.pt"  # PERSONA-PREREG.md: the opponent is a human-trained network that searches too
ARMS |= {"R55": ("deep", FOE), "R11": ("deep", f"{FOE} --first 1.0 --later 1.0"), "MIX": ("deep", f"{FOE} --first 1.0 --later 1.0 --other ../P4.pt")}
NETS = {"../P3.pt": "620146b08a5302ffd52e03463f42cb9455e549f4ed986b5bb1c660f7b355d622", "../P4.pt": "48926a2c88fe211aaa71b44d267eed3f1512033c14030ff2e2badf4407cae16d"}
SCREEN = ("BASE", "D1", "D4", "D4R", "D8")
PHASES = {"screen": (8268000, 64, 10), "confirm": (8268100, 100, 10), "persona": (8268600, 125, 8)}  # first seed, shards, pairs in a shard


def task(name):
    """(module, seed, pairs, args) registered for the shard PHASE-ARM-K."""
    phase, arm, k = name.split("-")
    first, shards, pairs = PHASES[phase]
    assert 0 <= int(k) < shards
    return ARMS[arm][0], first + int(k), pairs, ARMS[arm][1].split()


if __name__ == "__main__":
    phase = sys.argv[1]
    for k in range(PHASES[phase][1]):
        for a in SCREEN if phase == "screen" else ("R55", "MIX", "R11") if phase == "persona" else [sys.argv[2], "BASE"]:
            module, seed, pairs, args = task(f"{phase}-{a}-{k}")
            print(f"{phase}-{a}-{k} {module} {seed} {pairs} {' '.join(args)}")
