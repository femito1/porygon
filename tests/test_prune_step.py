import os, pathlib, subprocess
S = pathlib.Path(__file__).parents[1] / 'scripts/netv2_sighted/prune.sh'
def test_only_true_copies_free_the_memory(tmp_path):
    l, s = tmp_path / 'l/G9q/checkpoints', tmp_path / 's/20261228-7/G9q/checkpoints'; l.mkdir(parents=True); s.mkdir(parents=True)
    for i in range(1, 6): (l / f'ckpt_{i}.pt').write_text(str(i)); os.utime(l / f'ckpt_{i}.pt', (1000 + i,) * 2)
    for i, x in ((1, '1'), (2, ''), (5, '5')): (s / f'ckpt_{i}.pt').write_text(x)
    subprocess.run(['bash', str(S), str(tmp_path / 'l'), str(tmp_path / 's/*-7')], env=dict(os.environ, ONCE='1'), check=True, timeout=20)
    assert sorted(p.name for p in l.iterdir()) == ['ckpt_2.pt', 'ckpt_3.pt', 'ckpt_4.pt', 'ckpt_5.pt'] and len(list(s.iterdir())) == 3
