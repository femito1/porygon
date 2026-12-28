import os,subprocess,pathlib,pytest
S=pathlib.Path('scripts/netv2_size/safe.sh').resolve()
def go(t):
    e=dict(os.environ,SLURM_JOB_ID='7',SIZE_DIR=str(t/'shared'),SIZE_NEAR=str(t/'near'),SIZE_SAFE=str(t/'safe'),SAFE_ONCE='1')
    subprocess.run(['bash',str(S),'small'],env=e,check=True,timeout=20)
def w(p,b): p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(b)
def names(d): return sorted(p.name for p in d.rglob('*.pt'))
def test_only_what_the_shared_disk_lacks_is_kept(tmp_path):
    t=tmp_path; h=t/'near/ws-size-run-7-small/full'; near=t/'near/ws-size-7-small'; sh=t/'shared/small/full'; k=t/'safe/small/full'
    w(h/'run/checkpoints/ckpt_00000000010.pt',b'a'); w(h/'run/checkpoints/ckpt_00000000020.pt',b'b'); w(near/'00000000005.pt',b's5'); w(near/'00000000015.pt',b's15'); w(sh/'pool/00000000005.pt',b's5')
    go(t); assert names(k)==['00000000015.pt','ckpt_00000000020.pt']
    w(h/'run/checkpoints/ckpt_00000000030.pt',b'c'); go(t); assert names(k)==['00000000015.pt','ckpt_00000000030.pt']
    # the disk takes everything: the second copies go, the training's own files stay
    w(sh/'pool/00000000015.pt',b's15'); w(sh/'run/checkpoints/ckpt_00000000030.pt',b'c'); go(t)
    assert names(k)==['ckpt_00000000030.pt'] or names(k)==[]; assert len(names(h))==3 and len(names(near))==2
def test_a_half_copy_on_the_shared_disk_is_not_trusted(tmp_path):
    t=tmp_path; h=t/'near/ws-size-run-7-small/full'; near=t/'near/ws-size-7-small'; sh=t/'shared/small/full'; k=t/'safe/small/full'
    w(h/'run/checkpoints/ckpt_00000000020.pt',b'whole'); w(sh/'run/checkpoints/ckpt_00000000020.pt',b'who'); near.mkdir(parents=True)
    go(t); assert (k/'run/checkpoints/ckpt_00000000020.pt').read_bytes()==b'whole'
def test_a_finished_stage_leaves_the_home_disk(tmp_path):
    t=tmp_path; h=t/'near/ws-size-run-7-small/full'; near=t/'near/ws-size-7-small'; sh=t/'shared/small/full'; k=t/'safe/small/full'
    w(h/'run/checkpoints/ckpt_00000000020.pt',b'b'); near.mkdir(parents=True); go(t); assert names(k)
    w(sh/'final.pt',b'f'); go(t); assert names(k)==[]; assert names(h)
def test_only_the_four_newest_snapshots(tmp_path):
    t=tmp_path; h=t/'near/ws-size-run-7-small/full'; near=t/'near/ws-size-7-small'; k=t/'safe/small/full'; h.mkdir(parents=True)
    for i in range(1,7): w(near/f'{i:011d}.pt',b'%d'%i)
    go(t); assert names(k)==[f'{i:011d}.pt' for i in range(3,7)]
    w(near/'00000000007.pt',b'7'); go(t); assert names(k)==[f'{i:011d}.pt' for i in range(4,8)]; assert len(names(near))==7
