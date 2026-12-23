"""Task list of DEEP-PREREG.md: `python deep_tasks.py screen` or `python deep_tasks.py confirm ARM`. One line: NAME MODULE SEED PAIRS ARGS..."""
import sys

ARMS = {"BASE": ("honest", "--import"), "D1": ("deep", "--worlds 64 --depth 1"), "D4": ("deep", "--worlds 64 --depth 4"),
        "D4R": ("deep", "--worlds 64 --depth 4 --replace"),
        "D8": ("deep", "--worlds 64 --depth 8 --mean"),
        "D8F": ("deep", "--worlds 64 --depth 8 --mean --fast")}  # D8 in the Rust simulator: the arm of the confirmation
FOE = "--worlds 64 --depth 8 --mean --fast --foe-depth 4 --foe-net ../P3.pt"  # PERSONA-PREREG.md: the opponent is a human-trained network that searches too
ARMS |= {"R55": ("deep", FOE), "R11": ("deep", f"{FOE} --first 1.0 --later 1.0"), "MIX": ("deep", f"{FOE} --first 1.0 --later 1.0 --other ../P4.pt")}
ARMS |= {"ITEMS": ("deep", ARMS["MIX"][1] + " --know items"), "SEEN": ("deep", ARMS["MIX"][1] + " --know seen")}  # CEILING-PREREG.md
ARMS |= {"WIDE": ("deep", ARMS["MIX"][1] + " --min-prob 0.0"), "FREE": ("deep", ARMS["MIX"][1] + " --min-prob 0.0 --tau 0.0")}  # FREE-PREREG.md
ARMS |= {"INFORMED": ("deep", ARMS["MIX"][1] + " --exact --trust 0.5"), "EXACT": ("deep", ARMS["MIX"][1] + " --exact")}  # INFORMED-PREREG.md
ARMS |= {"P3": ARMS["MIX"], "J": ("deep", ARMS["MIX"][1].replace("../P3.pt", "../J.pt"))}  # netv2_rare/SEARCH-PREREG.md: the search stays, the network and the opponent change
ARMS |= {"G": ("deep", ARMS["MIX"][1].replace("../P3.pt", "../G.pt"))}  # netv2_sight/SEARCH-PREREG.md: G9P4 at 3.290 billion steps
NETS = {"../G.pt": "b585f6a0914aa997331b8859a499789164dacdebdcbeb725d58be828524ff860", "../J.pt": "d4cab2e4988a70aeb09ee170860a1c2fc41eb521139aa37723c7be72cc78d1b5", "../P3.pt": "620146b08a5302ffd52e03463f42cb9455e549f4ed986b5bb1c660f7b355d622", "../P4.pt": "48926a2c88fe211aaa71b44d267eed3f1512033c14030ff2e2badf4407cae16d"}
SCREEN = ("BASE", "D1", "D4", "D4R", "D8")
PHASES = {"screen": (8268000, 64, 10), "confirm": (8268100, 100, 10), "persona": (8268600, 125, 8), "ceiling": (8268600, 125, 8), "free": (8268600, 125, 8), "informed": (8268600, 125, 8), "raresearch": (8281000, 250, 8), "raresmoke": (8289000, 1, 1), "sightsearch": (8292000, 375, 8), "sightsmoke": (8298000, 1, 1)}  # first seed, shards, pairs in a shard


def task(name):
    """(module, seed, pairs, args) registered for the shard PHASE-ARM-K."""
    phase, arm, k = name.split("-")
    first, shards, pairs = PHASES[phase]
    assert 0 <= int(k) < shards and (phase not in ("ceiling", "free", "informed", "raresearch", "raresmoke", "sightsearch", "sightsmoke") or arm in {"sightsearch": ("P3", "G"), "sightsmoke": ("P3", "G"), "raresearch": ("P3", "J"), "raresmoke": ("P3", "J"), "ceiling": ("ITEMS", "SEEN", "MIX"), "free": ("FREE", "WIDE", "MIX"), "informed": ("INFORMED", "EXACT", "MIX")}[phase])
    return ARMS[arm][0], first + int(k) + (500 if arm in ("J", "G") else 0), pairs, ARMS[arm][1].split()


if __name__ == "__main__":
    phase = sys.argv[1]
    for k in range(PHASES[phase][1]):
        for a in SCREEN if phase == "screen" else ("R55", "MIX", "R11") if phase == "persona" else ("P3", "J") if phase.startswith("rare") else ("P3", "G") if phase.startswith("sight") else ("ITEMS", "SEEN") if phase == "ceiling" else ("FREE", "WIDE") if phase == "free" else (sys.argv[2:] or ("EXACT", "INFORMED")) if phase == "informed" else [sys.argv[2], "BASE"]:
            module, seed, pairs, args = task(f"{phase}-{a}-{k}")
            print(f"{phase}-{a}-{k} {module} {seed} {pairs} {' '.join(args)}")
