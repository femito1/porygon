"""The second copies of the main training's opponents give their place on the home disk back only when the shared disk has the same bytes (scripts/netv2_sighted/poolmove.sh)."""
import os
import subprocess
from pathlib import Path

S = Path(__file__).parents[1] / "scripts/netv2_sighted/poolmove.sh"


def test_only_what_is_there_twice_becomes_a_link(tmp_path):
    home, runs = tmp_path / "sighted/pool", tmp_path / "r1"
    a, b = runs / "j1/G9q/pool", runs / "j2/G9q/pool"
    for d in (home, a, b):
        d.mkdir(parents=True)
    for n, x in {"001.pt": "one", "002.pt": "two", "003.pt": "three", "004.pt": "four", "005.pt": "five"}.items():
        (home / n).write_text(x)
        if n != "005.pt":
            os.utime(home / n, (0, 0))
    (b / "001.pt").write_text("one"), (a / "002.pt").write_text("TWO"), (a / "003.pt").write_text("thr")  # the same; the same size with other bytes; cut off
    (b / "003.pt").write_text("three")
    env = {**os.environ, "PM_HOME": str(home), "PM_RUNS": str(runs), "PM_ONCE": "1", "PM_TRY": "0"}
    (runs / "pool-home").touch()  # a disk that takes nothing: no folder can be made
    subprocess.run(["bash", S], env=env, check=True, timeout=20)
    assert {f.name: f.is_symlink() for f in home.iterdir()} == {"001.pt": True, "002.pt": False, "003.pt": True, "004.pt": False, "005.pt": False}
    assert os.readlink(home / "003.pt") == str(b / "003.pt")
    assert (home / "003.pt").lstat().st_mtime == 0, "the link has the copy's time"
    (runs / "pool-home").unlink(), (runs / "pool-home").mkdir()
    (home / "006.pt").write_text("six"), os.utime(home / "006.pt", (0, 0)), (runs / "pool-home/006.pt").write_text("SIX")  # another file of the same name: both stay
    subprocess.run(["bash", S], env=env, check=True, timeout=20)
    assert [f.read_text() for f in sorted(home.iterdir())] == ["one", "two", "three", "four", "five", "six"]
    assert {f.name for f in home.iterdir() if f.is_symlink()} == {"001.pt", "002.pt", "003.pt", "004.pt"}, "a file younger than two minutes may still be written"
    assert sorted(f.name for f in (runs / "pool-home").iterdir()) == ["002.pt", "004.pt", "006.pt"] and (runs / "pool-home/006.pt").read_text() == "SIX" and (a / "002.pt").read_text() == "TWO"
    assert (runs / "pool-home/004.pt").stat().st_mtime == 0
