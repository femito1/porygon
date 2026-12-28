"""A second start of the size test's training in the same job must not delete what the full shared disk has refused (Codex's review of 2026-12-28)."""
import os, pathlib, re, subprocess
S = pathlib.Path(__file__).parents[1] / 'scripts/netv2_size/train.sh'
def part():
    s = S.read_text(); return s[s.index('for old in "${NEAR%/*}"'):s.index('publish() {')]
def sh(t, body, full=False):  # full: the shared disk refuses every write (a folder without write permission is not enough: rsync gives it back)
    (t / 'near').mkdir(exist_ok=True)
    pre = f'set -u; ARM=small A={t}/shared; NEAR={t}/near/ws-size-7-small; HERE={t}/near/ws-size-run-7-small; left() {{ echo 100; }}\n' + ('rsync() { echo "rsync: No space left on device" >&2; return 11; }\n' if full else '')
    return subprocess.run(['bash', '-c', pre + part() + body], capture_output=True, text=True, timeout=30, env=dict(os.environ, LC_ALL='C'))
def w(p, b): p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b)
def setup(t):
    w(t/'near/ws-size-run-7-small/full/run/checkpoints/ckpt_00000000020.pt', b'new'); w(t/'near/ws-size-7-small/00000000015.pt', b's15'); w(t/'near/ws-size-7-small/00000000005.pt', b's5')
    w(t/'near/ws-size-6-small/00000000005.pt', b'old'); w(t/'near/ws-size-run-6-small/full/run/checkpoints/ckpt_00000000010.pt', b'older job'); w(t/'shared/full/pool/00000000005.pt', b's5'); (t/'shared/full/run').mkdir()
def test_a_full_disk_costs_nothing_at_the_end_or_at_a_second_start(tmp_path):
    t = tmp_path; setup(t); r = sh(t, 'exit 0', full=True); r2 = sh(t, 'exit 0', full=True)
    assert 'they stay in' in r.stdout and 'they stay in' in r2.stdout
    assert (t/'near/ws-size-run-7-small/full/run/checkpoints/ckpt_00000000020.pt').read_bytes() == b'new' and (t/'near/ws-size-7-small/00000000015.pt').exists()
    assert (t/'near/ws-size-run-6-small').exists() and not (t/'near/ws-size-6-small').exists()
def test_when_the_disk_takes_them_the_copies_here_go(tmp_path):
    t = tmp_path; setup(t); r = sh(t, 'exit 0')
    assert (t/'shared/full/run/checkpoints/ckpt_00000000020.pt').read_bytes() == b'new' and (t/'shared/full/pool/00000000015.pt').read_bytes() == b's15', r.stderr
    assert not (t/'near/ws-size-7-small').exists() and not (t/'near/ws-size-run-7-small/full').exists()
def test_snapshots_are_saved_before_the_pool_is_copied_again():
    s = S.read_text(); run = s[s.index('\nrun() {'):]
    assert run.index('surely home "$r"') < run.index('surely far "$r/pool"') < run.index("rm -f \"$k\"; done  # snapshots newer") < run.index('near "$r/pool"')
def test_the_old_script_did_delete_them(tmp_path):
    old = subprocess.run(['git', 'show', 'aacbeff6:scripts/netv2_size/train.sh'], capture_output=True, text=True, cwd=S.parents[2]).stdout
    if not old: return
    line = next(l for l in old.splitlines() if l.startswith('for old in')); t = tmp_path; setup(t)
    subprocess.run(['bash', '-c', f'ARM=small NEAR={t}/near/ws-size-7-small\n{line}'], check=True)
    assert not (t/'near/ws-size-run-7-small').exists()
