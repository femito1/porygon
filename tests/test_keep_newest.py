import os, pathlib, subprocess
S = pathlib.Path(__file__).parents[1] / 'scripts/netv2_sighted/keep_newest.sh'
def go(t): subprocess.run(['bash', str(S), str(t / 'run'), str(t / 'keep')], env=dict(os.environ, KEEP_ONCE='1'), check=True, timeout=20)
def w(p, b, t): p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b); os.utime(p, (t, t))
def test_only_the_newest_state_is_kept_and_nothing_of_the_training_is_touched(tmp_path):
    t = tmp_path; w(t / 'run/checkpoints/ckpt_1.pt', b'1', 1000); w(t / 'run/checkpoints/ckpt_2.pt', b'2', 2000); go(t); go(t)
    assert [p.read_bytes() for p in (t / 'keep').glob('*.pt')] == [b'2']
    w(t / 'run/final_model.pt', b'end', 3000); go(t)
    assert [p.read_bytes() for p in (t / 'keep').glob('*.pt')] == [b'end'] and len(list((t / 'run').rglob('*.pt'))) == 3
