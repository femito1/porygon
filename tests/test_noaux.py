"""The training run without the side tasks (scripts/netv2_noaux): the gradient check on the real trainer code, and the driver with TERAMATCH's pretend trainer and match program."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import test_teramatch_driver as tm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "scripts/netv2_noaux"
MODEL = '''
import torch
class N:
    def __init__(self): self.p = {f"aux_{i}": torch.nn.Parameter(torch.zeros(1)) for i in range(22)} | {"trunk": torch.nn.Parameter(torch.zeros(1))}
    def named_parameters(self): return list(self.p.items())
    def param_groups(self, wd): return [{"params": list(self.p.values())}]
net_from_checkpoint = lambda ck, dev: N()
'''
OPT = {"state": {i: {"exp_avg": torch.full((1,), 1e-3)} for i in range(23)}}


def test_gradient_check(capsys):
    from porygon.v2 import train as T
    from scripts.netv2_noaux import auxcheck as A
    from test_v2_distill import rollout, tiny_net

    def once(coef):
        net, args = tiny_net(), T.parse_args(["--batch-size", "32", "--n-epochs", "1", "--aux-coef", str(coef)])
        A.seen.clear()
        T.aux_losses, torch.nn.utils.clip_grad_norm_ = A.aux, A.clip
        try:
            T.ppo_update(net, torch.optim.Adam(net.parameters(), lr=1e-3), rollout(), args, torch.device("cpu"), False, False)
        finally:
            T.aux_losses, torch.nn.utils.clip_grad_norm_ = A.real_aux, A.real_clip
        return "done" in A.seen

    assert once(0) and "AUXCHECK passed" in capsys.readouterr().out
    with pytest.raises(AssertionError, match="the trainer gathered a gradient"):
        once(0.1)
    real, A.real_aux = A.real_aux, lambda out, mb, m: A_real(out, mb, m) * 0
    A_real = real
    try:
        with pytest.raises(AssertionError, match="weight 0.1 none"):
            once(0)
    finally:
        A.real_aux = real


@pytest.fixture
def w(tmp_path):
    w = tm.World(tmp_path)
    old, w.d = w.d, w.root / "noaux"
    tree = w.d / "tree"
    (w.d).mkdir()
    shutil.copytree(old / "tree", tree)
    (tree / "scripts/netv2_noaux").mkdir()
    for x in ("train.sh", "budget.py", "eval.sh", "score.py", "rehearse.sh"):
        shutil.copy(HERE / x, tree / "scripts/netv2_noaux" / x)
    (tree / "scripts/netv2_noaux/auxcheck.py").write_text('print("AUXCHECK minibatch of 1: a pretend check\\nAUXCHECK passed")\nimport runpy; runpy.run_module("porygon.v2.train", run_name="__main__")\n')
    (tree / "src/porygon/v2/model.py").write_text(MODEL)
    f = tree / "src/porygon/v2/train.py"
    mark = 'o, _ = p.parse_known_args()'
    assert f.read_text().count(mark) == 1 and f.read_text().count('def say(x)') == 1
    f.write_text(f.read_text().replace(mark, 'a("--aux-coef", type=float); ' + mark).replace("def say(x)", 'if o.aux_coef == 0: ck["optimizer"] = {"state": {i: {"exp_avg": torch.zeros(1)} for i in range(23)}}\ndef say(x)', 1))
    # the finished control: as long as noaux will be, 200 updates' worth of pretend training
    w.d, keep = old, w.d
    tm.finished(w)
    w.d = keep
    for s in ("first", "second", "cd"):
        g = old / "control" / s / "final.pt"
        torch.save(torch.load(g) | {"optimizer": OPT}, g)
    base = w.cluster / "council/sight-20261220/sight-300.pt"
    shutil.copy(base, old / "control.pt")
    (w.d / "control").symlink_to(old / "control"), (w.d / "control.pt").symlink_to(old / "control.pt")
    sh = lambda c, cwd: subprocess.run(["bash", "-c", c], check=True, capture_output=True, text=True, cwd=cwd).stdout.strip()  # noqa: E731
    (w.d / "CODE").write_text(sh("find . -type f ! -path '*__pycache__*' | sort | xargs sha256sum", tree) + "\n")
    shutil.copy(old / "POOL", w.d / "POOL")
    s16 = lambda q: sh(f"sha256sum {q} | cut -c1-16", w.p)  # noqa: E731
    w.triple = f"{s16(w.d / 'CODE')} {s16(w.d / 'POOL')} {w.sha}"
    (w.d / "READY").write_text(w.triple + "\n")
    w.env = {("NX_" + k[3:] if k.startswith("TM_") else k): v for k, v in w.env.items()}
    w.env |= {"NX_DIR": str(w.d), "NX_TREE": str(tree), "NX_CONTROL": s16(old / "control/cd/final.pt")}
    match = w.cluster / "council/h2h/spd_h2h_tera.py"
    match.write_text(match.read_text().replace('"/tera/"', '"/noaux/cd/"'))
    w.env["NX_MD5"] = sh(f"md5sum < {match} | cut -c1-8", w.p)
    w.old = old
    w.start = lambda script="train.sh", **env: subprocess.Popen(["bash", str(tree / "scripts/netv2_noaux" / script)], env={**w.env, **env}, stdout=open(w.p / "out.txt", "a"), stderr=subprocess.STDOUT, start_new_session=True)
    return w


def why(w):
    return ((w.d / "STATUS").read_text() if (w.d / "STATUS").exists() else "") + (w.p / "out.txt").read_text()[-3000:]


def test_whole_run_with_a_crash(w):
    before = {f: f.read_bytes() for f in (w.old / "control").rglob("*") if f.is_file()}
    w.happens("crash", tm.S0 + 600000)
    assert w.run() == 0, why(w)
    s = w.status()
    assert (w.d / "DONE").exists() and not w.inline.exists() and "noaux second: from ckpt_" in s and "seed 9123101" in s and "seed 9123202" in s and "seed 9123103" in s
    t = (w.d / "TIME").read_text()  # the pretend control has other speeds: the match is played, but it is no verdict
    r = (w.d / "eval/RESULT.txt").read_text()
    assert t.startswith("NOT EQUAL TIME") and r.startswith("MATCHED DECISIONS ONLY, no verdict: D = +") and "noaux as side A / B" in r, (t, r)
    assert before == {f: f.read_bytes() for f in (w.old / "control").rglob("*") if f.is_file()}, "the control was touched"


def budget(w, d=None):
    return subprocess.run([sys.executable, str(w.d / "tree/scripts/netv2_noaux/budget.py"), str(d or w.d), "end"], capture_output=True, text=True, env={**w.env, "PYTHONPATH": str(w.d / "tree/src")})


def test_time_decisions_and_moments(w):
    shutil.copytree(w.old / "control", w.d / "noaux")
    shutil.copy(w.old / "control.pt", w.d / "noaux.pt")
    assert "the side tasks had a gradient" in budget(w).stderr
    for s in ("first", "second", "cd"):
        g = w.d / "noaux" / s / "final.pt"
        torch.save(torch.load(g) | {"optimizer": {"state": {i: {"exp_avg": torch.zeros(1)} for i in range(23)}}}, g)
    out = budget(w).stdout
    assert out.startswith("EQUAL TIME: control 1.48 h, noaux 1.48 h (+0.0%)"), out
    (w.d / "TIME").write_text(out)
    assert w.run("eval.sh") == 0, why(w)
    assert (w.d / "eval/RESULT.txt").read_text().startswith("ADVANCE: D = +")
    for s, k in (("cd", 7),):  # fewer decisions than the control
        g = w.d / "noaux" / s
        lines = (g / "stdout.log").read_text().splitlines()[:-k]
        (g / "stdout.log").write_text("\n".join(lines) + "\n")
        c = torch.load(g / "final.pt")
        c["counters"] = {"steps": c["counters"]["steps"] - k * 41000, "updates": c["counters"]["updates"] - k}
        torch.save(c, g / "final.pt")
    assert "not the same number of decisions" in budget(w).stderr


def test_not_with_another_control(w):
    assert w.run(NX_CONTROL="0" * 16) == 1 and "the control is not the finished one" in w.status()


def test_rehearsal(w):
    (w.d / "READY").unlink()
    env = {"NX_ROOT": str(w.root), "MOCK_SLEEP": "0.4", "NX_KILL_AFTER": "0.3", "NX_NSH": "2"}
    assert w.run("rehearse.sh", **env) == 0, (w.p / "out.txt").read_text()[-3000:]
    assert (w.d / "READY").read_text().strip() == w.triple and "killed on purpose" in (w.root / "noaux-rehearsal/STATUS").read_text() and not (w.d / "STATUS").exists()


def test_verdicts():
    from scripts.netv2_noaux.score import text
    half = [0.5] * 1000
    v = lambda up, time="EQUAL TIME: x", void=0: text([([0.75] * up + half[up:], void), (half, 0)], time).split(":")[0]  # noqa: E731
    assert v(0) == "CLOSED" and v(80) == "ADVANCE" and v(76) == "UNDECIDED" and v(80, void=41) == "VOID"
    assert v(80, "NOT EQUAL TIME (more than 5%): x") == "MATCHED DECISIONS ONLY, no verdict"
    with pytest.raises(AssertionError):
        v(80, "?")


def test_only_the_side_tasks_differ():
    """The trainer's command line is TERAMATCH's but for --aux-coef; seeds, steps and stage arguments are its control's."""
    a, b = ((ROOT / "scripts" / x / "train.sh").read_text() for x in ("netv2_teramatch", "netv2_noaux"))
    cmd = lambda t: t[t.index("--format gen9randombattle"):t.index('"$@" >> "$h/stdout.log"')].replace("TM_", "NX_")  # noqa: E731
    assert cmd(a).replace("--aux-coef 0.1", "--aux-coef 0") == cmd(b) and cmd(a) != cmd(b)
    runs = lambda t, arm: [" ".join(x.split()).replace(arm, "ARM") for x in t.splitlines() if x.startswith(f"run {arm} ")]  # noqa: E731
    assert runs(a, "control") == runs(b, "noaux") and len(runs(b, "noaux")) == 3
    line = lambda t: next(x for x in t.splitlines() if x.startswith("BASE=")).replace("TM_", "NX_")  # noqa: E731
    assert line(a) == line(b)
