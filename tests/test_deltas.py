"""Sanity checks for Phase 2 deltas (CPU, random weights, no downloads)."""

import json

import pytest
import torch

from src import deltas as Dm
from src import model as M


@pytest.fixture(scope="module")
def clip():
    torch.manual_seed(0)
    model, _, _, _ = M.load_clip("ViT-B-16-quickgelu", pretrained=None)
    return model


def test_vo_matches_hand_computation(clip):
    """Without folding or centring, sith's VO for head h must equal W_V[h]^T W_O[:, h]^T (right-mult form)."""
    vo = Dm.vo_matrices(clip, [11], fold_ln=False, center=False)
    assert vo.shape == (1, 12, 768, 768)
    block = M.visual_blocks(clip)[11]
    D, H = 768, 12
    hd = D // H
    w_v = block.attn.in_proj_weight[2 * D:]          # (D, D), rows = value outputs
    w_o = block.attn.out_proj.weight                  # (D, D)
    for h in (0, 7):
        expected = w_v[h * hd:(h + 1) * hd].T @ w_o[:, h * hd:(h + 1) * hd].T
        assert torch.allclose(vo[0, h], expected.float(), atol=1e-5)


def test_vo_sum_over_heads_reproduces_attention_value_path(clip):
    """Sum over heads of x @ VO_h equals out_proj(v_proj(x)) without biases: checks the head split."""
    vo = Dm.vo_matrices(clip, [10], fold_ln=False, center=False)[0]
    block = M.visual_blocks(clip)[10]
    x = torch.randn(3, 768)
    D = 768
    direct = (x @ block.attn.in_proj_weight[2 * D:].T) @ block.attn.out_proj.weight.T
    assert torch.allclose(torch.einsum("nd,hde->ne", x, vo), direct, atol=1e-4)


def test_fold_ln_with_identity_layernorm_is_a_no_op(clip):
    block = M.visual_blocks(clip)[11]
    with torch.no_grad():
        block.ln_1.weight.fill_(1.0)
        block.ln_1.bias.zero_()
    a = Dm.vo_matrices(clip, [11], fold_ln=True, center=False)
    b = Dm.vo_matrices(clip, [11], fold_ln=False, center=False)
    assert torch.allclose(a, b, atol=1e-6)


def test_centring_removes_the_all_ones_output_direction(clip):
    vo = Dm.vo_matrices(clip, [11], fold_ln=True, center=True)
    mlp = Dm.mlp_out_matrices(clip, [11], center=True)
    ones = torch.ones(768)
    assert (vo[0] @ ones).abs().max() < 1e-4      # columns (written dim) sum to zero
    assert (mlp[0] @ ones).abs().max() < 1e-4
    assert mlp.shape == (1, 3072, 768)


def test_delta_svd_known_rank_one():
    u = torch.randn(10)
    v = torch.nn.functional.normalize(torch.randn(6), dim=0)
    delta = (3.0 * torch.outer(u / u.norm(), v)).unsqueeze(0)    # rank 1, singular value 3
    s, vh = Dm.delta_svd(delta, rank=2)
    assert s.shape == (1, 2) and vh.shape == (1, 2, 6)
    assert s[0, 0] == pytest.approx(3.0, rel=1e-5) and s[0, 1] == pytest.approx(0.0, abs=1e-5)
    assert torch.allclose(vh[0, 0].abs(), v.abs(), atol=1e-5)  # output direction recovered (up to sign)
    st = Dm.spectrum_stats(torch.linalg.svdvals(delta[0]))
    assert st["top_energy"]["1"] == pytest.approx(1.0) and st["effective_rank"] == pytest.approx(1.0)


def test_analyse_zero_change_and_reconstruction():
    pre = torch.randn(2, 3, 20, 8)
    stats, s, vh = Dm.analyse(pre, pre.clone(), rank=4)
    assert len(stats) == 6 and all(x["delta_norm"] == 0 for x in stats)
    ft = pre + torch.randn_like(pre)
    stats, s, vh = Dm.analyse(pre, ft, rank=8)                    # full rank (min(20, 8) = 8)
    u_full, _, _ = torch.linalg.svd(ft - pre, full_matrices=False)
    # top-k energy of all 8 directions is the whole change
    assert stats[0]["top_energy"]["8"] == pytest.approx(1.0)
    assert stats[0]["delta_norm"] == pytest.approx((ft - pre)[0, 0].norm().item(), rel=1e-5)
    assert s.shape == (2, 3, 8) and vh.shape == (2, 3, 8, 8)


def test_deltas_end_to_end(tmp_path, clip):
    """Random 'pretrained' model and a perturbed fake checkpoint: JSON and .pt written, resume skips."""
    M.freeze_for_finetune(clip, 6)
    torch.manual_seed(0)
    model, _, _, _ = M.load_clip("ViT-B-16-quickgelu", pretrained=None)  # what main() will load (seed 0)
    M.freeze_for_finetune(model, 6)
    pre = M.trainable_state_dict(model)
    ft = {k: v.clone() for k, v in pre.items()}
    ft["visual.transformer.resblocks.11.mlp.c_proj.weight"] += 0.01 * torch.randn_like(
        ft["visual.transformer.resblocks.11.mlp.c_proj.weight"])
    ft["visual.transformer.resblocks.8.attn.out_proj.weight"] += 0.01 * torch.randn_like(
        ft["visual.transformer.resblocks.8.attn.out_proj.weight"])
    ck = tmp_path / "finetune_flowers_vitb16_seed0.pt"
    torch.save(ft, ck)
    args = ["--config", "configs/phase2_deltas_flowers.yaml", "--set", "model.pretrained=null",
            f"checkpoints=[{ck}]", f"output.results_dir={tmp_path}/res", f"output.directions_dir={tmp_path}/dirs",
            "deltas.rank=4"]
    out = Dm.main(args)
    assert out is not None and len(out["vo"]) == 72 and len(out["mlp"]) == 6
    mlp = {x["layer"]: x["delta_norm"] for x in out["mlp"]}
    assert mlp[11] > 0 and all(mlp[l] == 0 for l in (6, 7, 8, 9, 10))          # only block 11 MLP changed
    vo_changed = {x["layer"] for x in out["vo"] if x["delta_norm"] > 0}
    assert vo_changed == {8}                                                     # only block 8 attention changed
    saved = torch.load(tmp_path / "dirs" / "deltas_flowers_finetune_flowers_vitb16_seed0.pt")
    assert saved["vo_vh"].shape == (6, 12, 4, 768) and saved["mlp_vh"].shape == (6, 4, 768)
    json.loads((tmp_path / "res" / "deltas_flowers_finetune_flowers_vitb16_seed0.json").read_text())
    assert Dm.main(args) is None                                                 # resume: nothing redone
