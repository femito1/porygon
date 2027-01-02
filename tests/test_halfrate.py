"""The training run with half the learning rate (scripts/netv2_halfrate): the rates it is held to against the trainer's own schedule, and the driver with TERAMATCH's pretend trainer and match program."""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import test_teramatch_driver as tm  # noqa: E402

from porygon.v2.train import wsd_lr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "scripts/netv2_halfrate"
SCHEDULE = '''
import math
def lr_at(s):  # the trainer's own schedule (porygon.v2.train.wsd_lr), after the warm-up
    f = o.final_lr_frac if o.cooldown_start is not None else 1
    x = min(1, (s - o.cooldown_start) / (o.total_steps - o.cooldown_start)) if o.cooldown_start is not None else 0
    return (o.lr if not (L / "rate").exists() else 7e-5) * (f + (1 - f) * 0.5 * (1 + math.cos(math.pi * x)))
'''


def rates(arm, stage, lr, length):
    """gives a pretend finished stage the learning rates of a real one"""
    log, net, start = arm / stage / "stdout.log", arm / stage / "final.pt", torch.load(arm / "second/final.pt")["counters"]["steps"]
    at = lambda s: wsd_lr(s, lr, 1000000, start if stage == "cd" else None, start + length, 7e-6 / lr)  # noqa: E731
    log.write_text(re.sub(r"steps ([\d,]+) (\(\+\d+\) sps \d+) kl", lambda m: f"steps {m[1]} {m[2]} lr {at(int(m[1].replace(',', ''))):.2e} pg -0.01 kl", log.read_text()))
    c = torch.load(net)
    torch.save(c | {"optimizer": {"param_groups": [{"lr": at(c["counters"]["steps"])}] * 2}}, net)


@pytest.fixture
def w(tmp_path):
    w = tm.World(tmp_path)
    old, w.d = w.d, w.root / "halfrate"
    tree = w.d / "tree"
    (w.d).mkdir()
    shutil.copytree(old / "tree", tree)
    (tree / "scripts/netv2_halfrate").mkdir()
    for x in ("train.sh", "budget.py", "eval.sh", "score.py", "rehearse.sh"):
        shutil.copy(HERE / x, tree / "scripts/netv2_halfrate" / x)
    f = tree / "src/porygon/v2/train.py"
    text = f.read_text()
    for a, b in (("o, _ = p.parse_known_args()", 'a("--lr", type=float); a("--final-lr-frac", type=float); a("--cooldown-start", type=int); o, _ = p.parse_known_args()'), ("def say(x)", SCHEDULE + "def say(x)"),
                 ("collect_sps 1 kl", "collect_sps 1 lr {lr_at(s):.2e} pg -0.01 kl"), ("ck[\"counters\"] = dict(steps=s, updates=upd)", "ck[\"counters\"] = dict(steps=s, updates=upd); ck[\"optimizer\"] = {\"param_groups\": [{\"lr\": lr_at(s)}] * 2}")):
        assert text.count(a) == 1, a
        text = text.replace(a, b)
    f.write_text(text)
    # the finished control: as long as halfrate will be, 200 updates' worth of pretend training
    w.d, keep = old, w.d
    tm.finished(w)
    w.d = keep
    for s in ("first", "second", "cd"):
        rates(old / "control", s, 7e-5, 5000000)
    base = w.cluster / "council/sight-20261220/sight-300.pt"
    shutil.copy(base, old / "control.pt")
    (w.d / "control").symlink_to(old / "control"), (w.d / "control.pt").symlink_to(old / "control.pt")
    sh = lambda c, cwd: subprocess.run(["bash", "-c", c], check=True, capture_output=True, text=True, cwd=cwd).stdout.strip()  # noqa: E731
    (w.d / "CODE").write_text(sh("find . -type f ! -path '*__pycache__*' | sort | xargs sha256sum", tree) + "\n")
    shutil.copy(old / "POOL", w.d / "POOL")
    s16 = lambda q: sh(f"sha256sum {q} | cut -c1-16", w.p)  # noqa: E731
    w.triple = f"{s16(w.d / 'CODE')} {s16(w.d / 'POOL')} {w.sha}"
    (w.d / "READY").write_text(w.triple + "\n")
    w.env = {("HR_" + k[3:] if k.startswith("TM_") else k): v for k, v in w.env.items()}
    w.env |= {"HR_DIR": str(w.d), "HR_TREE": str(tree), "HR_CONTROL": s16(old / "control/cd/final.pt")}
    match = w.cluster / "council/h2h/spd_h2h_tera.py"
    match.write_text(match.read_text().replace('"/tera/"', '"/halfrate/cd/"'))
    w.env["HR_MD5"] = sh(f"md5sum < {match} | cut -c1-8", w.p)
    w.old = old
    w.start = lambda script="train.sh", **env: subprocess.Popen(["bash", str(tree / "scripts/netv2_halfrate" / script)], env={**w.env, **env}, stdout=open(w.p / "out.txt", "a"), stderr=subprocess.STDOUT, start_new_session=True)
    return w


def why(w):
    return ((w.d / "STATUS").read_text() if (w.d / "STATUS").exists() else "") + (w.p / "out.txt").read_text()[-3000:]


def test_whole_run_with_a_crash(w):
    before = {f: f.read_bytes() for f in (w.old / "control").rglob("*") if f.is_file()}
    w.happens("crash", tm.S0 + 600000)
    assert w.run() == 0, why(w)
    s = w.status()
    assert (w.d / "DONE").exists() and not w.inline.exists() and "halfrate second: from ckpt_" in s and "seed 9123101" in s and "seed 9123202" in s and "seed 9123103" in s
    t = (w.d / "TIME").read_text()  # the pretend control has other speeds: the match is played, but it is no verdict
    r = (w.d / "eval/RESULT.txt").read_text()
    assert t.startswith("NOT EQUAL TIME") and r.startswith("MATCHED DECISIONS ONLY, no verdict: D = +") and "halfrate as side A / B" in r, (t, r)
    assert before == {f: f.read_bytes() for f in (w.old / "control").rglob("*") if f.is_file()}, "the control was touched"


def budget(w, d=None):
    return subprocess.run([sys.executable, str(w.d / "tree/scripts/netv2_halfrate/budget.py"), str(d or w.d), "end"], capture_output=True, text=True, env={**w.env, "PYTHONPATH": str(w.d / "tree/src")})


def test_time_and_learning_rates(w):
    shutil.copytree(w.old / "control", w.d / "halfrate")
    shutil.copy(w.old / "control.pt", w.d / "halfrate.pt")
    assert "'learning rate at'" in budget(w).stderr, "the control's own rates pass for halfrate's"
    for s in ("first", "second", "cd"):
        log = w.d / "halfrate" / s / "stdout.log"
        log.write_text(re.sub(r" lr \S+ pg -0.01", "", log.read_text()))
        rates(w.d / "halfrate", s, 3.5e-5, 200000)
    out = budget(w)
    assert out.stdout.startswith("EQUAL TIME: control 1.48 h, halfrate 1.48 h (+0.0%)") and "learning rate of halfrate: 3.50e-05 to 3.50e-05, 3.50e-05 to 3.50e-05" in out.stdout and out.stdout.strip().endswith("to 7.00e-06"), out
    (w.d / "TIME").write_text(out.stdout)
    assert w.run("eval.sh") == 0, why(w)
    assert (w.d / "eval/RESULT.txt").read_text().startswith("ADVANCE: D = +")
    c = torch.load(w.d / "halfrate/first/final.pt")
    torch.save(c | {"optimizer": {"param_groups": [{"lr": 3.5e-5}, {"lr": 7e-5}]}}, w.d / "halfrate/first/final.pt")
    assert "the optimizer's learning rate" in budget(w).stderr
    torch.save(c, w.d / "halfrate/first/final.pt")
    g = w.d / "halfrate/cd"  # fewer decisions than the control
    (g / "stdout.log").write_text("\n".join((g / "stdout.log").read_text().splitlines()[:-7]) + "\n")
    c = torch.load(g / "final.pt")
    c["counters"] = {k: v - 7 * n for (k, v), n in zip(c["counters"].items(), (41000, 1))}
    torch.save(c, g / "final.pt")
    assert "not the same number of decisions" in budget(w).stderr


def test_a_trainer_with_the_old_rate_gives_no_result(w):
    w.happens("rate", 0)
    assert w.run() == 1 and "learning rate at" in (w.d / "FAILED").read_text() and not (w.d / "eval").exists(), why(w)


def test_registered_rates_are_the_trainers():
    """budget.py's own formula against the schedule in the trainer; the real first updates of the control's cooldown are in PREREG.md"""
    sys.argv[1:1] = ["."]  # budget.py reads its folder from the command line
    try:
        from scripts.netv2_halfrate import budget as b
    finally:
        del sys.argv[1]
    s = 5749063685
    for arm, lr, last in (("control", 7e-5, 0.1), ("halfrate", 3.5e-5, 0.2)):
        for k in range(0, 5100000, 41500):
            assert b.rate(arm, "cd", s + k, s, 5000000) == pytest.approx(wsd_lr(s + k, lr, 1000000, s, s + 5000000, last), rel=1e-12)
        assert b.rate(arm, "first", s, s, 5000000) == lr == wsd_lr(s, lr, 1000000, None, s, last)
    assert b.rate("control", "cd", s + 5000000, s, 5000000) == pytest.approx(7e-6) == b.rate("halfrate", "cd", s + 5000000, s, 5000000)


def test_not_with_another_control(w):
    assert w.run(HR_CONTROL="0" * 16) == 1 and "the control is not the finished one" in w.status()


def test_rehearsal(w):
    (w.d / "READY").unlink()
    env = {"HR_ROOT": str(w.root), "HR_REH": str(w.p), "MOCK_SLEEP": "0.4", "HR_KILL_AFTER": "0.3", "HR_NSH": "2"}
    assert w.run("rehearse.sh", **env) == 0, (w.p / "out.txt").read_text()[-3000:]
    assert (w.d / "READY").read_text().strip() == w.triple and "killed on purpose" in (w.d / "rehearsal-STATUS.txt").read_text() and not (w.d / "STATUS").exists() and not (w.p / "halfrate-rehearsal-home").exists()


def test_verdicts():
    from scripts.netv2_halfrate.score import text
    half = [0.5] * 1000
    v = lambda up, time="EQUAL TIME: x", void=0: text([([0.75] * up + half[up:], void), (half, 0)], time).split(":")[0]  # noqa: E731
    assert v(0) == "CLOSED" and v(80) == "ADVANCE" and v(76) == "UNDECIDED" and v(80, void=41) == "VOID"
    assert v(80, "NOT EQUAL TIME (more than 5%): x") == "MATCHED DECISIONS ONLY, no verdict"
    with pytest.raises(AssertionError):
        v(80, "?")


def test_only_the_learning_rate_differs():
    """The trainer's command line is TERAMATCH's but for --lr and the fraction that the cooldown ends at; seeds, steps and the other stage arguments are its control's."""
    a, b = ((ROOT / "scripts" / x / "train.sh").read_text() for x in ("netv2_teramatch", "netv2_halfrate"))
    cmd = lambda t: t[t.index("--format gen9randombattle"):t.index('"$@" >> "$h/stdout.log"')].replace("TM_", "HR_")  # noqa: E731
    assert cmd(a).replace("--lr 7e-05 ", "--lr 3.5e-05 ") == cmd(b) and cmd(a) != cmd(b)
    runs = lambda t, arm: [" ".join(x.split()).replace(arm, "ARM") for x in t.splitlines() if x.startswith(f"run {arm} ")]  # noqa: E731
    x, y = runs(a, "control"), runs(b, "halfrate")
    assert x[:2] == y[:2] and x[2].replace("--final-lr-frac 0.1", "--final-lr-frac 0.2") == y[2] != x[2] and len(y) == 3
    line = lambda t: next(x for x in t.splitlines() if x.startswith("BASE=")).replace("TM_", "HR_")  # noqa: E731
    assert line(a) == line(b)
