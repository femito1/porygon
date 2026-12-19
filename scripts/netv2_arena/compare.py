"""where.py's groups side by side: the arena against the control (mirror.py's games against a copy of our own network).
python scripts/netv2_arena/compare.py ARENA.txt COPY.txt    (two outputs of where.py)"""
import re
import sys


def read(path):
    groups, section = {}, ""
    for line in open(path):
        if m := re.match(r"^  (.+?)\s{2,}(\d+)\s+([+-]\d+\.\d+) \+- (\d+\.\d+)\s+([+-]\d+\.\d+)\s*$", line):
            groups[section, m[1].strip()] = float(m[3]), float(m[4]) / 1.96, float(m[5])
        elif line.strip() and not line.startswith(" "):
            section = line.split(":")[0].strip()
    return groups


arena, copy = map(read, sys.argv[1:3])
print("group: mean step x100 (points a game) in the arena | against a copy | difference of the steps, z")
for (section, name), a in arena.items():
    if c := copy.get((section, name)):
        z = (a[0] - c[0]) / (a[1] ** 2 + c[1] ** 2) ** 0.5
        print(f"{section[:32]:32s} {name[:32]:32s} {a[0]:+6.2f} ({a[2]:+6.2f}) | {c[0]:+6.2f} ({c[2]:+6.2f}) | {a[0] - c[0]:+6.2f} {z:+5.1f}")
