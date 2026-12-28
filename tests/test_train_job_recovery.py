"""What the job script does when a disk, a helper or a card fails (Codex's review of 2026-12-28)."""
import os, pathlib, subprocess, time
S = (pathlib.Path(__file__).parents[1] / 'scripts/slurm_train_v2.sbatch').read_text()
def cut(a, b): return S[S.index(a):S.index(b, S.index(a))]
def sh(body, **env): return subprocess.run(['bash', '-c', 'set -euo pipefail\n' + body], capture_output=True, text=True, timeout=30, env=dict(os.environ, **env))
def w(p, b, t): p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b); os.utime(p, (t, t))
def test_old_checkpoints_leave_the_memory_only_with_a_true_copy(tmp_path):
    L, J = tmp_path / 'local', tmp_path / 'job'
    for i in range(1, 7): w(L / f'run/G9q/checkpoints/ckpt_{i}.pt', b'%d' % i, 1000 + i); w(L / f'run/checkpoints/ckpt_{i}.pt', b'%d' % i, 1000 + i)
    for i in (1, 2, 4, 5): w(J / f'G9q/checkpoints/ckpt_{i}.pt', b'%d' % i, 1000 + i)
    (J / 'G9q/checkpoints/ckpt_2.pt').write_bytes(b'')  # a full disk leaves empty files
    r = sh(f'LOCAL={L} JOB_DIR={J}\n' + cut('prune() {', 'mirror() {') + 'prune; echo rc $?'); assert 'rc 0' in r.stdout, r.stderr
    assert sorted(p.name for p in (L / 'run/G9q/checkpoints').iterdir()) == ['ckpt_2.pt', 'ckpt_3.pt', 'ckpt_5.pt', 'ckpt_6.pt']  # 1 and 4 are safe; 2 is broken there, 3 is not there; 5 and 6 are the newest
    assert len(list((L / 'run/checkpoints').iterdir())) == 6
def watch(tmp_path, ages):
    L = tmp_path / 'local'; now = time.time()
    for name, age in ages.items(): w(L / 'run' / name, b'x', now - age)
    body = cut('# the newest of the job', 'echo "$(date -u +%T) train.log silent').replace('|| continue', '|| exit 0')
    return 'REQUEUE' in sh(f'LOCAL={L}\n' + body + ' echo REQUEUE; fi').stdout
def test_a_dead_helper_does_not_requeue_a_healthy_training(tmp_path): assert not watch(tmp_path, {'train.log': 3600, 'G9q/train.log': 20})
def test_a_silent_training_is_requeued(tmp_path): assert watch(tmp_path, {'train.log': 3600, 'G9q/train.log': 3000})
def test_an_inline_command_or_a_hold_keeps_it(tmp_path): assert not watch(tmp_path, {'train.log': 60, 'G9q/train.log': 90000})
def test_no_log_yet(tmp_path): (tmp_path / 'local/run').mkdir(parents=True); assert not watch(tmp_path, {})
def card(tmp_path, cuda, code, pending):
    b = tmp_path / 'bin'; b.mkdir(exist_ok=True); log = tmp_path / 'log'; log.write_text('')
    for name, body in {'py': f'case "$2" in *cuda*) exit {0 if cuda else 1};; *) exit {0 if code else 1};; esac', 'squeue': f'echo {pending}', 'sbatch': f'echo sbatch "$@" >> {log}', 'scontrol': f'echo scontrol "$@" >> {log}'}.items():
        (b / name).write_text('#!/bin/bash\n' + body + '\n'); (b / name).chmod(0o755)
    body = 'RESUB=(--job-name=x) RUN_NAME=r1 SLURM_JOB_NAME=x\n' + cut('P=$(ulimit -Su)', '[ -f pokemon-showdown/package.json ]') + 'echo TRAINS\n'
    r = sh('ulimit -Su hard\n' + body, PY=str(b / 'py'), PATH=f'{b}:{os.environ["PATH"]}'); return r, log.read_text()
def test_a_good_card_trains(tmp_path): r, l = card(tmp_path, 1, 1, ''); assert 'TRAINS' in r.stdout and l == '', r.stderr
def test_a_broken_card_uses_the_successor_that_waits(tmp_path): r, l = card(tmp_path, 0, 1, '77'); assert r.returncode == 1 and 'scontrol update jobid=77 ExcNodeList=' in l and 'sbatch' not in l
def test_a_broken_card_without_successor_submits_one(tmp_path): r, l = card(tmp_path, 0, 1, ''); assert r.returncode == 1 and l.count('sbatch') == 2 and 'scontrol' not in l  # one line: the command and the script's name
def test_broken_code_is_no_broken_card(tmp_path): r, l = card(tmp_path, 1, 0, ''); assert r.returncode == 1 and l == '' and 'does not load' in r.stderr
def test_too_few_processes(tmp_path):
    r = sh(cut('P=$(ulimit -Su)', 'if ! "$PY"').replace('$(ulimit -Su)', '100') + 'echo TRAINS'); assert r.returncode == 3 and 'TRAINS' not in r.stdout
def test_old_opponents_are_linked_not_copied_again(tmp_path):
    R, L = tmp_path / 'runs', tmp_path / 'local'; J = R / '20261228-2'
    for i in range(3): w(R / f'20261227-1/G9q/pool/{i}.pt', b'old%d' % i, 1000 + i); w(L / f'run/G9q/pool/{i}.pt', b'old%d' % i, 1000 + i)
    w(L / 'run/G9q/pool/9.pt', b'new', 5000); w(L / 'run/stdout.log', b'a', 6000); w(R / '20261227-1/stdout.log', b'b', 6000 - 1); (L / 'pool').mkdir()
    r = sh(f'RUNS={R} LOCAL={L} JOB_DIR={J}\n' + cut('LINKS=();', '# "|| true": when') + 'mirror; echo rc $?; echo more >> $LOCAL/run/stdout.log; mirror; echo rc $?'); assert r.stdout.count('rc 0') == 2, r.stderr
    assert all((J / f'G9q/pool/{i}.pt').samefile(R / f'20261227-1/G9q/pool/{i}.pt') for i in range(3)) and (J / 'G9q/pool/9.pt').read_bytes() == b'new'
    assert (J / 'stdout.log').read_text() == 'amore\n' and (R / '20261227-1/stdout.log').read_text() == 'b'  # a file that goes on is never written into the old folder
    first = sh(f'RUNS={tmp_path}/none LOCAL={L} JOB_DIR={tmp_path}/none/1\n' + cut('LINKS=();', '# "|| true": when') + 'mirror; echo rc $?'); assert 'rc 0' in first.stdout, first.stderr
