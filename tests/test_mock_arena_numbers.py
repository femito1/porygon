"""The mock arena's battles by arm: on 2026-12-28 every arm got the last arm's battles, and a timing test that waits for both arms would never have ended."""
import ast
from itertools import islice
from pathlib import Path

from scripts.pkmnbot.arms import pick

SOURCE = Path(__file__).resolve().parent.parent / "scripts/pkmnbot/mock_arena.py"  # it runs when it is imported: only the functions are taken


def test_every_arm_gets_its_own_battles():
    tree = ast.parse(SOURCE.read_text())
    m = {"pick": pick, "TRIAL": "trial-3", "ARMS": "live,sight"}
    exec(compile(ast.Module([x for x in tree.body if getattr(x, "name", "") in ("arm_of", "numbers_of")], []), str(SOURCE), "exec"), m)
    used = [x for x in ast.walk(tree) if isinstance(x, ast.DictComp) and "numbers_of(a)" in ast.unparse(x)]
    assert len(used) == 1
    mine = {a: m["numbers_of"](a) for a in ("live", "sight")}
    got = {a: list(islice(n, 40)) for a, n in mine.items()}
    assert all(m["arm_of"](f"battle-gen9randombattle-{n}") == a for a, ns in got.items() for n in ns)
    assert sorted(got["live"] + got["sight"])[:40] == list(range(40))
