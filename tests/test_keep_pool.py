"""scripts/netv2_sighted/keep_pool.py and nv2_reseed of netv2.env.v31: opponents that the shared disk has refused are kept on the home disk, and the next job takes them from there."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from porygon.v2.model import Net, load, save  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ENV = (ROOT / "scripts/netv2_sighted/netv2.env.v31").read_text()


def keep(t, *more):
    path = os.pathsep.join(map(str, (ROOT / "src", ROOT / "scripts")))
    return subprocess.run([sys.executable, str(ROOT / "scripts/netv2_sighted/keep_pool.py"), str(t / "local/run/G9q/pool"), str(t / "runs"), "G9q", str(t / "home"), "--after", "3", "--once", *more],
                          env={**os.environ, "PYTHONPATH": path, "CUDA_VISIBLE_DEVICES": ""}, capture_output=True, text=True, timeout=60)


def make(t, count=8):
    pool, shared = t / "local/run/G9q/pool", t / "runs/20261228-1/G9q/pool"
    pool.mkdir(parents=True), shared.mkdir(parents=True)
    net = Net(4, d_model=32, n_layers=1, n_heads=2)
    for i in range(count):
        save(net, pool / f"{i:011d}.pt")
        os.utime(pool / f"{i:011d}.pt", (1_000_000 + i, 1_000_000 + i))
    shutil.copy2(pool / "00000000005.pt", shared)
    return pool, shared


def test_only_what_the_shared_disk_lacks_is_kept(tmp_path):
    pool, _ = make(tmp_path)
    before = {p.name: p.read_bytes() for p in pool.glob("*.pt")}
    r = keep(tmp_path)
    home = tmp_path / "home"
    assert sorted(p.name for p in home.iterdir()) == ["00000000004.pt", "00000000006.pt", "00000000007.pt"], r.stderr
    for p in home.iterdir():
        assert p.stat().st_mtime == (pool / p.name).stat().st_mtime and p.stat().st_size < (pool / p.name).stat().st_size
        for x, y in zip(load(pool / p.name).parameters(), load(p).parameters(), strict=True):
            assert torch.equal(x.half().float(), y)
    assert before == {p.name: p.read_bytes() for p in pool.glob("*.pt")}
    assert keep(tmp_path).stdout == ""  # nothing new, nothing done


def test_no_answer_from_the_shared_disk_and_the_cap(tmp_path):
    pool, shared = make(tmp_path)
    size = (pool / "00000000004.pt").stat().st_size
    r = keep(tmp_path, "--cap", str(int(size * 1.7)))
    assert len(list((tmp_path / "home").iterdir())) == 2 and "full at" in r.stdout, r.stderr
    shutil.rmtree(tmp_path / "home"), shutil.rmtree(tmp_path / "runs")
    assert "no folder" in keep(tmp_path).stdout and not list((tmp_path / "home").iterdir())


def test_links_to_the_shared_disk_take_no_room_and_a_dead_one_counts_as_missing(tmp_path):
    pool, _ = make(tmp_path)
    home, cap = tmp_path / "home", str(int((pool / "00000000004.pt").stat().st_size * 1.2))
    keep(tmp_path, "--cap", cap)
    assert [p.name for p in home.iterdir()] == ["00000000004.pt"]
    (home / "00000000004.pt").rename(tmp_path / "brought.pt"), (home / "00000000004.pt").symlink_to(tmp_path / "brought.pt")
    keep(tmp_path, "--cap", cap)
    assert sorted(p.name for p in home.iterdir()) == ["00000000004.pt", "00000000006.pt"]
    (tmp_path / "brought.pt").unlink()
    keep(tmp_path)
    assert sorted(p.name for p in home.iterdir() if p.is_file() and not p.is_symlink()) == ["00000000004.pt", "00000000006.pt", "00000000007.pt"]


def test_a_name_on_the_shared_disk_proves_nothing(tmp_path):
    pool, shared = make(tmp_path)
    (shared / "00000000006.pt").write_bytes((pool / "00000000006.pt").read_bytes()[:-500])  # cut off by a full disk
    other = Net(4, d_model=32, n_layers=1, n_heads=2)
    with torch.no_grad():
        next(other.parameters()).add_(1)
    save(other, shared / "00000000007.pt")  # a whole file with another network
    r = keep(tmp_path)
    assert sorted(p.name for p in (tmp_path / "home").iterdir()) == ["00000000004.pt", "00000000006.pt", "00000000007.pt"], r.stderr  # 5 is there, whole
    assert "NOT whole on the shared disk: 00000000006.pt" in r.stdout and "disk: 00000000007.pt" in r.stdout and "00000000005" not in r.stdout


def test_short_of_room_it_takes_fewer_and_the_others_follow(tmp_path):
    pool, _ = make(tmp_path, 30)
    size, home = (pool / "00000000004.pt").stat().st_size, tmp_path / "home"
    keep(tmp_path, "--cap", str(10 ** 9), "--spread", "1e-6")
    (small,) = {p.stat().st_size for p in home.iterdir()}
    shutil.rmtree(home)
    keep(tmp_path, "--cap", str(20 * small), "--spread", "1e-6")
    got = [int(p.stem) for p in sorted(home.iterdir())]
    assert got[:17] == [4, *range(6, 22)] and {b - a for a, b in zip(got[17:], got[18:])} <= {4, 9} and len(got) == 19, (got, size, small)  # every one up to 80%, then one in four
    for p in list(home.iterdir())[:12]:
        p.rename(tmp_path / p.name), p.symlink_to(tmp_path / p.name)
    keep(tmp_path, "--cap", str(20 * small), "--spread", "1e-6")
    assert len(list(home.iterdir())) == 25  # all but 5, which the shared disk has


def test_a_half_written_opponent_waits(tmp_path):
    pool, _ = make(tmp_path)
    (pool / "00000000009.pt").write_bytes(b"half")
    r = keep(tmp_path)
    assert "NOT kept 00000000009.pt" in r.stdout and len(list((tmp_path / "home").iterdir())) == 3


@pytest.mark.parametrize("lineage, count", [("G9q", 9), ("G9P4", 6)])
def test_the_next_job_takes_them_too(tmp_path, lineage, count):
    md, home, local = tmp_path / f"runs/1/{lineage}", tmp_path / "sighted/pool", tmp_path / "local"
    (md / "pool/frozen").mkdir(parents=True), (md / "checkpoints").mkdir(), home.mkdir(parents=True), (local / "run").mkdir(parents=True)
    for i in range(6):
        (md / f"pool/{i}.pt").write_text(f"shared {i}")
        os.utime(md / f"pool/{i}.pt", (1000 + i, 1000 + i))
    for i in range(5, 9):  # 5 lies in both: the shared disk's copy counts
        (home / f"{i}.pt").write_text(f"home {i}")
        os.utime(home / f"{i}.pt", (2000 + i, 2000 + i))
    os.utime(home / "5.pt", (1005, 1005))
    body = ENV[ENV.index("nv2_reseed() {"):]
    body = body[:body.index("\n}\n") + 3]
    r = subprocess.run(["bash", "-c", f"set -euo pipefail\n{body}\nnv2_reseed {lineage} {md}/checkpoints/x.pt; wait"], env={**os.environ, "LOCAL": str(local), "NV2_SIGHTED": str(home.parent)}, capture_output=True, text=True, timeout=30)
    got = {p.name: (p.read_text(), p.stat().st_mtime) for p in (local / f"run/{lineage}/pool").glob("*.pt")}
    assert len(got) == count and got["5.pt"] == ("shared 5", 1005), r.stderr
    log = (local / "run/train.log").read_text()
    assert "missing: none" in log and (f"opponents: {count} here" in log)
    if lineage == "G9q":
        assert got["8.pt"] == ("home 8", 2008)
