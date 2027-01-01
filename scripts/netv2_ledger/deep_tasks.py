"""Task list of DEEP-PREREG.md: `python deep_tasks.py screen` or `python deep_tasks.py confirm ARM`. One line: NAME MODULE SEED PAIRS ARGS..."""
import sys
from pathlib import Path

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
ARMS |= {f"T{x}": ("deep", ARMS[x][1] + " --mirror ../T.pt") for x in ("P3", "G")}  # netv2_twin/PREREG.md: only the simulated copy of ourselves sees its own Tera types
WORLDS = Path(__file__).with_name("SIZE_WORLDS")  # netv2_size/PREREG.md: the big network's worlds, measured before its first game (time_worlds.py)
ARMS |= {f"B{x}": ("deep", ARMS[x][1].replace("--worlds 64", f"--worlds {WORLDS.read_text().strip() if WORLDS.exists() else 'unknown'}")) for x in ("P3", "G")}
COUNTER = Path(__file__).with_name("COUNTER_WORLDS")  # netv2_counter/PREREG.md: worlds with --counter for the same thinking time, measured before its first game
ARMS |= {f"C{x}": ("deep", ARMS[x][1].replace("--worlds 64", f"--worlds {COUNTER.read_text().strip() if COUNTER.exists() else 'unknown'}") + " --counter") for x in ("P3", "G")}
TERA = Path(__file__).with_name("TERA_WORLDS")  # netv2_main7085/TERASEARCH.md: worlds of the network with the two-sided Tera inputs for its control's thinking time
ARMS |= {f"W{x}": ("deep", ARMS[x][1].replace("--worlds 64", f"--worlds {TERA.read_text().strip() if TERA.exists() else 'unknown'}")) for x in ("P3", "G")}
ARMS |= {f"H{x}": ("deep", ARMS[x][1].replace("--worlds 64 --depth 8", "--worlds 80 --depth 6")) for x in ("P3", "G")}  # netv2_main7085/SIXTURNS.md
ARMS |= {f"M{x}": ("deep", ARMS[x][1] + " --know moves") for x in ("P3", "G")}  # netv2_moves/PREREG.md: told the hidden moves of the Pokemon it has seen (cheats; to measure what they are worth)
DEDUCE = Path(__file__).with_name("DEDUCE_WORLDS")  # netv2_deduce/MATCH-PREREG.md: worlds with --deduce for the same thinking time, measured before its first game
ARMS |= {f"E{x}": ("deep", ARMS[x][1].replace("--worlds 64", f"--worlds {DEDUCE.read_text().strip() if DEDUCE.exists() else 'unknown'}") + " --deduce") for x in ("P3", "G")}
NETS = {"../T.pt": "7969697382c42b9d8abff365a240b91e5664f97f68fc9b6c615841d6594d69f5", "../G.pt": "b585f6a0914aa997331b8859a499789164dacdebdcbeb725d58be828524ff860", "../J.pt": "d4cab2e4988a70aeb09ee170860a1c2fc41eb521139aa37723c7be72cc78d1b5", "../P3.pt": "620146b08a5302ffd52e03463f42cb9455e549f4ed986b5bb1c660f7b355d622", "../P4.pt": "48926a2c88fe211aaa71b44d267eed3f1512033c14030ff2e2badf4407cae16d"}
SCREEN = ("BASE", "D1", "D4", "D4R", "D8")
PHASES = {"screen": (8268000, 64, 10), "confirm": (8268100, 100, 10), "persona": (8268600, 125, 8), "ceiling": (8268600, 125, 8), "free": (8268600, 125, 8), "informed": (8268600, 125, 8), "raresearch": (8281000, 250, 8), "raresmoke": (8289000, 1, 1), "sightsearch": (8292000, 375, 8), "sightsmoke": (8298000, 1, 1), "twin": (8292000, 375, 8), "twinnew": (8293000, 375, 8), "twinsmoke": (8298000, 1, 1),
          "size": (8292000, 375, 8), "sizenew": (8293000, 375, 8), "sizesmoke": (8298000, 1, 1),
          "counter": (8296000, 400, 10), "countersmoke": (8298000, 1, 1), "main7085": (8451000, 375, 8),
          "moves": (8461000, 150, 8), "movessmoke": (8298000, 1, 2),
          "deduce": (8471000, 400, 10), "deducesmoke": (8298000, 1, 1)}  # first seed, shards, pairs in a shard


def task(name):
    """(module, seed, pairs, args) registered for the shard PHASE-ARM-K."""
    phase, arm, k = name.split("-")
    first, shards, pairs = PHASES[phase]
    assert 0 <= int(k) < shards and (phase not in ("ceiling", "free", "informed", "raresearch", "raresmoke", "sightsearch", "sightsmoke", "twin", "twinnew", "twinsmoke", "size", "sizenew", "sizesmoke", "counter", "countersmoke", "main7085", "moves", "movessmoke", "deduce", "deducesmoke") or arm in {**{x: ("P3", "G", "EP3", "EG") for x in ("deduce", "deducesmoke")}, "main7085": ("P3", "G", "WP3", "WG", "HP3", "HG"), **{x: ("P3", "G", "MP3", "MG") for x in ("moves", "movessmoke")}, **{x: ("P3", "G", "BP3", "BG") for x in ("size", "sizenew", "sizesmoke")}, **{x: ("P3", "G", "CP3", "CG") for x in ("counter", "countersmoke")}, "twin": ("TP3", "TG"), "twinnew": ("P3", "G", "TP3", "TG"), "twinsmoke": ("P3", "TP3", "TG"), "sightsearch": ("P3", "G"), "sightsmoke": ("P3", "G"), "raresearch": ("P3", "J"), "raresmoke": ("P3", "J"), "ceiling": ("ITEMS", "SEEN", "MIX"), "free": ("FREE", "WIDE", "MIX"), "informed": ("INFORMED", "EXACT", "MIX")}[phase])
    return ARMS[arm][0], first + int(k) + (500 if arm in ("J", "G", "TG", "BG", "CG", "WG", "HG", "MG", "EG") else 0), pairs, ARMS[arm][1].split()


if __name__ == "__main__":
    phase = sys.argv[1]
    if phase == "twinall":  # netv2_twin/PREREG.md: both arms side by side, the seeds of SIGHT's search test (whose live arm is played) and new ones
        for k in range(375):
            for name in (f"twin-TP3-{k}", f"twin-TG-{k}", *(f"twinnew-{a}-{k}" for a in ("P3", "TP3", "G", "TG"))):
                module, seed, pairs, args = task(name)
                print(f"{name} {module} {seed} {pairs} {' '.join(args)}")
        sys.exit()
    if phase in ("counterall", "deduceall"):  # counterall | deduceall 1 | 2: the shards up to the look of netv2_counter/PREREG.md (netv2_deduce/MATCH-PREREG.md), and those after it; both arms side by side
        test, x = phase[:-3], {"counterall": "C", "deduceall": "E"}[phase]
        for k in {"1": range(160), "2": range(160, 400)}[sys.argv[2]]:
            for name in (f"{test}-{a}-{k}" for a in ("P3", f"{x}P3", "G", f"{x}G")):
                module, seed, pairs, args = task(name)
                print(f"{name} {module} {seed} {pairs} {' '.join(args)}")
        sys.exit()
    if phase == "main7085":  # main7085 [W | H]: netv2_main7085, one list for each network or search, the opponents side by side
        for k in range(375):
            for name in (f"main7085-{''.join(sys.argv[2:])}{a}-{k}" for a in ("P3", "G")):
                module, seed, pairs, args = task(name)
                print(f"{name} {module} {seed} {pairs} {' '.join(args)}")
        sys.exit()
    if phase == "moves":  # netv2_moves: both searches and both opponents side by side
        for k in range(150):
            for name in (f"moves-{a}-{k}" for a in ("P3", "MP3", "G", "MG")):
                module, seed, pairs, args = task(name)
                print(f"{name} {module} {seed} {pairs} {' '.join(args)}")
        sys.exit()
    if phase == "sizeall":  # sizeall small | big: netv2_size/PREREG.md, the seeds of netv2_twin
        for k in range(375):
            for name in (f"{p}-{'B' * (sys.argv[2] == 'big')}{a}-{k}" for p in ("size", "sizenew") for a in ("P3", "G")):
                module, seed, pairs, args = task(name)
                print(f"{name} {module} {seed} {pairs} {' '.join(args)}")
        sys.exit()
    for k in range(PHASES[phase][1]):
        for a in SCREEN if phase == "screen" else ("R55", "MIX", "R11") if phase == "persona" else ("P3", "J") if phase.startswith("rare") else ("P3", "G") if phase.startswith("sight") else ("ITEMS", "SEEN") if phase == "ceiling" else ("FREE", "WIDE") if phase == "free" else (sys.argv[2:] or ("EXACT", "INFORMED")) if phase == "informed" else [sys.argv[2], "BASE"]:
            module, seed, pairs, args = task(f"{phase}-{a}-{k}")
            print(f"{phase}-{a}-{k} {module} {seed} {pairs} {' '.join(args)}")
