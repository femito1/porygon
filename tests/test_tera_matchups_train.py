"""Adding the two-sided Tera inputs to a trained checkpoint (scripts/netv2_teramatch/upgrade.py) and training on in the real trainer: the same network at the start, optimizer state moved by name, old pool networks
beside new ones with their own damage layer."""
import shutil
import threading

import numpy as np
import pytest
import torch

from porygon.v2.model import Net, batch_to_tensors, load, model_keys, net_from_checkpoint, save
from porygon.v2.synthetic import synthetic_obs
from porygon.v2.train import Trainer, parse_args
from scripts.netv2_teramatch.upgrade import group_names, upgrade
from tests.test_v2_actor_buffers import SMALL, SMALL_ARGS, needs_fastenv, small_net


def train(run, *extra, updates, frozen):
    args = parse_args(["--format", "gen9randombattle", "--collector", "fastenv", "--fastenv-workers", "1", "--fastenv-battles", "10", "--n-battles", "4", "--pool-battles", "6", "--p-baseline", "0",
                       "--p-frozen", "0.3", "--frozen", str(frozen), "--stacked-opp", "--snapshot-cache", "8", "--rollout", "160", "--batch-size", "64", "--n-epochs", "1", "--eval-battles", "0", "--no-bf16",
                       "--snapshot-every", "160", "--checkpoint-every", "100000", "--max-updates", str(updates), "--device", "cpu", "--seed", "0", "--run-dir", str(run), "--no-overlap", "--own-tera-visible",
                       "--kl-anchor", str(frozen), "--kl-anchor-coef", "0.1", *SMALL_ARGS, *extra])
    tr = Trainer(args)
    fired = threading.Event()
    dog = threading.Timer(300, lambda: (fired.set(), tr.stop.set()))
    dog.start()
    try:
        tr.run()
    finally:
        dog.cancel()
        tr.log_file.close()
    assert not fired.is_set()
    return tr, (run / "train.log").read_text()


@needs_fastenv
def test_upgrade_and_train_on(tmp_path):
    frozen = tmp_path / "old-frozen.pt"
    save(small_net(6), frozen)  # a network from before: no own Tera types, no new inputs
    _, log = train(tmp_path / "a", updates=3, frozen=frozen)
    src = tmp_path / "a" / "final_model.pt"
    ck = torch.load(src, map_location="cpu", weights_only=False)
    out = upgrade(ck, 9123100)
    dst = tmp_path / "up.pt"
    torch.save(out, dst)
    old, new = net_from_checkpoint(ck).eval(), load(dst)
    assert not old.cfg["tera_matchups"] and new.cfg["tera_matchups"] and new.own_tera_visible and out["counters"] == ck["counters"]
    ob = synthetic_obs(9, 40, 9, np.random.default_rng(1))
    t = batch_to_tensors(ob, "cpu", keys=model_keys(9))
    with torch.no_grad():
        a, b = old(t), new(t)
        for k in ("logits", "value", "win_logit"):
            assert torch.equal(a[k], b[k])
        for k in a["aux"]:
            assert torch.equal(a["aux"][k], b["aux"][k])
    # the optimizer's state follows the names, although the positions shift
    names_old, names_new = sum(group_names(old), []), sum(group_names(new), [])
    assert names_old != names_new[:len(names_old)] and {n for n in names_new if n not in names_old} == {f"matchup_mlp.{i}.{x}" for i in (0, 2) for x in ("weight", "bias")}
    at = {n: i for i, n in enumerate(names_new)}
    for i, n in enumerate(names_old):
        assert (i in ck["optimizer"]["state"]) == (at[n] in out["optimizer"]["state"]), n
        if i in ck["optimizer"]["state"]:
            assert torch.equal(ck["optimizer"]["state"][i]["exp_avg"], out["optimizer"]["state"][at[n]]["exp_avg"]), n
    assert not any(at[n] in out["optimizer"]["state"] for n in names_new if n not in names_old)
    assert torch.equal(out["ema"]["state_dict"]["matchup_mlp.0.weight"], out["state_dict"]["matchup_mlp.0.weight"]) and torch.equal(out["ema"]["state_dict"]["matchup_mlp.2.weight"], torch.zeros_like(out["ema"]["state_dict"]["matchup_mlp.2.weight"]))
    with pytest.raises(AssertionError):
        upgrade(out, 1)
    # and on in the trainer, with the old snapshots in the pool
    shutil.copytree(tmp_path / "a" / "pool", tmp_path / "b" / "pool")
    before = {p.name for p in (tmp_path / "b" / "pool").glob("[0-9]*.pt")}
    assert before
    tr, log = train(tmp_path / "b", "--resume", str(dst), updates=ck["counters"]["updates"] + 5, frozen=frozen)
    assert "stacked forward failed" not in log and log.count(" upd ") >= 3, log[-2000:]
    pool = sorted(p.name for p in (tmp_path / "b" / "pool").glob("[0-9]*.pt"))
    fresh = [n for n in pool if n not in before]
    assert fresh and before <= set(pool)
    names, rng = [fresh[-1], sorted(before)[-1], "frozen/old-frozen.pt", fresh[0], sorted(before)[0]], np.random.default_rng(2)
    acts, st = tr._opp_act_many([(n, synthetic_obs(9, 6, 8, rng)) for n in names])  # old and new networks side by side: each kind in a stack of its own
    assert [tr.snapshots[n].cfg["tera_matchups"] for n in names] == [True, False, False, True, False] and st["opp_uniform"] == 0 and len(acts) == 5
    bare = Net(9, **SMALL, use_damage=False)  # a pool network without any damage layer plays as itself, not at random (the trainer compiles on the GPU only: here as if it did)
    save(bare, tmp_path / "b" / "pool" / "frozen" / "bare.pt")
    tr.compile = True
    _, st = tr._opp_act_many([("frozen/bare.pt", synthetic_obs(9, 6, 8, rng))])
    assert st["opp_uniform"] == 0 and tr.snapshots["frozen/bare.pt"].damage is None
    done = load(tmp_path / "b" / "final_model.pt")
    assert done.cfg["tera_matchups"] and done.own_tera_visible and (done.matchup_mlp[-1].weight != 0).any()
    again, log = train(tmp_path / "b", "--resume", str(tmp_path / "b" / "final_model.pt"), updates=ck["counters"]["updates"] + 7, frozen=frozen)
    assert again.net.cfg["tera_matchups"]


def test_compiled_layer_equals_the_eager_one():
    """What the trainer uses on the GPU: the compiled layer without trimming; and a pool network of the other kind gets a layer of its own kind."""
    from porygon.v2.damage import DamageFeatures
    ob = synthetic_obs(9, 12, 9, np.random.default_rng(4))
    from porygon.v2.damage import FCOL
    ob["field_num"][:, [FCOL[k] for k in ("force_switch", "wait", "no_active", "gravity", "used_tera", "opp_used_tera")]] = 0
    ob["field_num"][:, FCOL["can_tera"]], ob["tera_p"][:, 6:] = 1, 0
    ob["tera_p"][:, 6:, 3:7] = 0.25
    t = batch_to_tensors(ob, "cpu", keys=model_keys(9))
    eager = DamageFeatures(9, tera_matchups=True)(t)
    graph = torch.compile(DamageFeatures(9, trim=False, tera_matchups=True), dynamic=True, backend="aot_eager")
    for n in (12, 7):
        got = graph({k: v[:n] for k, v in t.items()})
        for k in eager:
            assert torch.allclose(got[k], eager[k][:n], atol=1e-5), k

    class Fake:
        def __init__(self, kind):
            self.cfg, self.made, self.damage = {"tera_matchups": kind}, 0, "a layer"

        def compile_damage(self):
            self.made += 1
            self._damage_compiled = ("own", self.cfg["tera_matchups"])
    tr = object.__new__(Trainer)
    tr.actor = Fake(True)
    tr.actor._damage_compiled = "actor's"
    nets = [Fake(True), Fake(False), Fake(False)]
    for n in nets:
        tr._share_damage(n)
    assert [n._damage_compiled for n in nets] == ["actor's", ("own", False), ("own", False)] and [n.made for n in nets] == [0, 1, 0]
