import os
import shutil

import pytest

torch = pytest.importorskip("torch")

from porygon.v2.model import Net, load, save  # noqa: E402
from scripts.compact_snapshot_pool import run  # noqa: E402


def make_pool(tmp_path, count=7):
    pool, originals = tmp_path / "pool", tmp_path / "originals"
    (pool / "frozen").mkdir(parents=True)
    net = Net(4, d_model=32, n_layers=1, n_heads=2)
    for i in range(count):
        path = pool / f"{i:011d}.pt"
        save(net, path)
        os.utime(path, (1_000_000 + i, 1_000_000 + i))
    shutil.copy2(pool / "00000000000.pt", pool / "frozen" / "best.pt")
    shutil.copytree(pool, originals)
    return pool, originals


def test_compacts_only_old_backed_up_files(tmp_path):
    pool, originals = make_pool(tmp_path)
    (originals / "00000000001.pt").unlink()
    result = run(pool, originals, keep=4)
    assert (result["eligible"], result["compacted"], result["no_original"]) == (3, 2, 1)
    small = pool / "00000000000.pt"
    assert small.stat().st_mtime == 1_000_000 and small.stat().st_size < (originals / small.name).stat().st_size
    for name in ("00000000001.pt", "00000000003.pt", "frozen/best.pt"):
        assert (pool / name).stat().st_size == (pool / "frozen" / "best.pt").stat().st_size
    a, b = load(originals / small.name), load(small)
    for (key, x), (_, y) in zip(a.named_parameters(), b.named_parameters(), strict=True):
        assert y.dtype == torch.float32 and torch.equal(x.half().float(), y), key
    assert not list(pool.glob("*.tmp"))
    again = run(pool, originals, keep=4)
    assert (again["compacted"], again["already"], again["freed"]) == (0, 2, 0)


def test_dry_run_changes_nothing(tmp_path):
    pool, originals = make_pool(tmp_path)
    before = {p.name: p.read_bytes() for p in pool.glob("*.pt")}
    assert run(pool, originals, keep=4, dry_run=True)["compacted"] == 3
    assert before == {p.name: p.read_bytes() for p in pool.glob("*.pt")}
