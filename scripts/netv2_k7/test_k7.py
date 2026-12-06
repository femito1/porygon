"""Scientific-mechanics checks without a GPU or live battle server."""
import copy
import importlib.util
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
import torch

SPEC = importlib.util.spec_from_file_location("k7_probe", Path(__file__).with_name("k7_update_probe.py"))
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def test_production_tail_clock():
    assert probe.batches(40960, 4096) == [4096] * 10
    assert probe.batches(40960, 8192) == [8192] * 5
    assert probe.batches(40960, 32768) == [32768, 8192]
    assert probe.batches(9, 4) == [4, 4]  # production skips a singleton


def data_and_net():
    from porygon.v2.model import Net
    from porygon.v2.workers import Packer, empty_like_blob
    packer = Packer(9)
    data = packer.unpack([empty_like_blob(packer) for _ in range(10)])
    data["action_mask"][:, [6, 7]] = 1
    data["action"] = np.array([6, 7] * 5, dtype=np.int64)
    data["adv"] = np.linspace(-1, 1, 10).astype(np.float32)
    data["ret"] = data["adv"].copy()
    data["value"] = np.zeros(10, dtype=np.float32)
    data["logp"] = np.full(10, -np.log(2), dtype=np.float32)
    data["drop_seed"] = np.zeros(10, dtype=np.int64)
    data["opp_cls"] = np.full(10, -1, dtype=np.int64)
    for k in ("aux_item", "aux_ability", "aux_tera", "aux_move_in_set", "aux_unseen"):
        data[k].fill(-1)
    net = Net(9, use_damage=False, use_tables=False, d_model=16, n_layers=1,
              n_heads=2, ffn_mult=1, d_move=8, d_species=8, d_move_emb=8,
              d_item=4, d_ability=4, d_type=4, pair_hidden=4, value_hidden=8)
    return data, net


def test_heldout_kl_exact_identity_then_detects_policy_shift():
    data, parent = data_and_net()
    child = copy.deepcopy(parent)
    unchanged = probe.evaluate(child, parent, data, "cpu", chunk=3)
    assert unchanged["kl_parent_candidate"] == pytest.approx(0, abs=1e-7)
    assert unchanged["surrogate_gain"] == pytest.approx(0, abs=1e-7)
    # A wrapper changes one legal logit, preserving model input and value.
    class Shift(torch.nn.Module):
        gen = 9
        def forward(self, obs, aux=False):
            out = child(obs, aux=aux)
            out["logits"] = out["logits"].clone()
            out["logits"][:, 6] += 1
            return out
    changed = probe.evaluate(Shift(), parent, data, "cpu", chunk=4)
    expected = np.log((1 + np.e) / 2) - .5
    assert changed["kl_parent_candidate"] == pytest.approx(expected, abs=1e-6)
    assert probe.finite_tree(changed)


def test_real_production_update_restores_adam_and_counts_short_tail():
    from porygon.v2.train import parse_args, ppo_update
    data, parent = data_and_net()
    cfg = parse_args(["--batch-size", "6", "--micro-batch", "3", "--n-epochs", "2"])
    opt = torch.optim.AdamW(parent.param_groups(.01), lr=7e-5, eps=1e-5)
    # Populate real Adam moments before taking the immutable starting state.
    for parameter in parent.parameters():
        parameter.grad = torch.full_like(parameter, .001)
    opt.step()
    state = copy.deepcopy(opt.state_dict())
    final = []
    for _ in range(2):
        net = copy.deepcopy(parent)
        candidate_opt = torch.optim.AdamW(net.param_groups(.01), lr=7e-5, eps=1e-5)
        candidate_opt.load_state_dict(copy.deepcopy(state))
        count = [0]
        hook = candidate_opt.register_step_post_hook(lambda *_: count.__setitem__(0, count[0] + 1))
        probe.seed_all(913)
        result = ppo_update(net, candidate_opt, data, cfg, torch.device("cpu"), False, False)
        hook.remove()
        assert count[0] == 4  # two epochs, [6,4] in each
        assert probe.finite_tree(result)
        final.append({k: v.clone() for k, v in net.state_dict().items()})
    assert all(torch.equal(final[0][k], final[1][k]) for k in final[0])


def test_nonfinite_metrics_rejected():
    assert not probe.finite_tree({"a": [{"b": float("nan")} ]})
    assert not probe.finite_tree({"a": float("inf")})


def test_recipe_rejects_missing_changed_or_cooled_fields():
    config = dict(collector="fastenv", no_overlap=True, no_bf16=True, decoupled=False,
                  micro_batch=2048, batch_size=4096, rollout=40960, n_epochs=3,
                  lr=7e-5, max_grad_norm=.5, clip_range=.1, weight_decay=.01,
                  cooldown_start=None)
    probe.validate_recipe(SimpleNamespace(**config), {"optimizer": {}})
    for name, value in (("micro_batch", 1024), ("clip_range", .2), ("max_grad_norm", 1.),
                        ("n_epochs", 2), ("cooldown_start", 100)):
        with pytest.raises(ValueError):
            probe.validate_recipe(SimpleNamespace(**(config | {name: value})), {"optimizer": {}})
    del config["no_bf16"]
    with pytest.raises(ValueError):
        probe.validate_recipe(SimpleNamespace(**config), {"optimizer": {}})


def test_restored_adam_rejects_wrong_hyperparameters_shapes_and_nan():
    parameter = torch.nn.Parameter(torch.ones(2, 3))
    opt = torch.optim.AdamW([parameter], lr=7e-5, betas=(.9, .999), eps=1e-5, weight_decay=.01)
    parameter.grad = torch.ones_like(parameter)
    opt.step()
    probe.validate_adam(opt, [.01])
    for key, value in (("eps", 1e-8), ("betas", (.8, .999)), ("weight_decay", 0.)):
        original = opt.param_groups[0][key]
        opt.param_groups[0][key] = value
        with pytest.raises(ValueError):
            probe.validate_adam(opt, [.01])
        opt.param_groups[0][key] = original
    saved = opt.state[parameter]["exp_avg"]
    opt.state[parameter]["exp_avg"] = torch.ones(6)
    with pytest.raises(ValueError):
        probe.validate_adam(opt, [.01])
    opt.state[parameter]["exp_avg"] = saved
    saved[0, 0] = float("nan")
    with pytest.raises(ValueError):
        probe.validate_adam(opt, [.01])
