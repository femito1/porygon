import os, pathlib, subprocess
S = pathlib.Path(__file__).parents[1] / 'scripts/pkmnbot/live/move.sh'
def go(t, squeue, srun, at='now'):
    b, d = t / 'bin', t / 'bot'; b.mkdir(); (d / 'live').mkdir(parents=True); (t / 'n').write_text('0')
    for n, x in {'squeue': f'n=$(($(cat {t}/n) + 1)); echo $n > {t}/n; ' + squeue, 'srun': f'echo srun >> {t}/calls; ' + srun}.items(): (b / n).write_text('#!/bin/bash\n' + x + '\n'); (b / n).chmod(0o755)
    (d / 'start-in-job.sh').write_text(f'echo "start $1" >> {t}/calls\n'); (t / 'calls').write_text('')
    r = subprocess.run(['bash', str(S), '1', '2', at], env=dict(os.environ, PATH=f'{b}:{os.environ["PATH"]}', BOT_DIR=str(d), POLL='0', USER='u'), timeout=30)
    return r.returncode, (t / 'calls').read_text().split('\n')[:-1], (d / 'live/HANDOVER').read_text()
def test_it_leaves_and_starts_when_the_new_job_runs(tmp_path):
    rc, c, h = go(tmp_path, 'echo 1 RUNNING; [ $n -gt 3 ] && echo 2 RUNNING || echo 2 PENDING', 'echo gone'); assert rc == 0 and c == ['srun', 'start 2'], h
def test_a_bot_that_does_not_leave_is_never_doubled(tmp_path):
    rc, c, h = go(tmp_path, 'echo 1 RUNNING; echo 2 RUNNING', 'echo still'); assert rc == 1 and 'start 2' not in c and 'a person has to look' in h
def test_a_silent_squeue_is_no_ended_job(tmp_path):
    rc, c, h = go(tmp_path, 'exit 1', 'exit 1'); assert rc == 1 and 'start 2' not in c
def test_the_old_job_has_ended_before_the_time(tmp_path):
    rc, c, h = go(tmp_path, 'echo 2 RUNNING', 'echo never', at='2099-01-01T00:00:00Z'); assert rc == 0 and c == ['start 2'], h
