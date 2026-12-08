"""Sanity checks for Phase 2 labelling (CPU, random weights, tiny made-up concept book)."""

import json

import pytest
import torch
import torch.nn.functional as F

from src import label as Lm
from src import model as M


@pytest.fixture(scope="module")
def clip():
    torch.manual_seed(0)
    model, _, _, _ = M.load_clip("ViT-B-16-quickgelu", pretrained=None)
    return model.eval()


def fake_pt(L=2, H=12, r=6, D=768):
    torch.manual_seed(1)
    return {"layers": list(range(12 - L, 12)), "rank": r,
            "vo_vh": F.normalize(torch.randn(L, H, r, D), dim=-1).half(),
            "vo_s": torch.rand(L, H, r).sort(-1, descending=True).values,
            "mlp_vh": F.normalize(torch.randn(L, r, D), dim=-1).half(),
            "mlp_s": torch.rand(L, r).sort(-1, descending=True).values}


def test_prepare_dictionary_unit_norm_and_centred():
    d = Lm.prepare_dictionary(torch.randn(50, 512) * 3 + 1)
    assert torch.allclose(d.norm(dim=-1), torch.ones(50), atol=1e-5)
    assert d.mean(0).norm() < 0.5       # centred before the last normalize, so close to zero


def test_select_directions_counts_order_and_signs():
    pt = fake_pt()
    v, meta = Lm.select_directions(pt, k_vo=4, k_mlp=3, both_signs=True)
    assert v.shape == (2 * (12 * 4 + 3) * 2, 768) and len(meta) == len(v)
    assert torch.allclose(v[0], -v[1]) and meta[0]["sign"] == 1 and meta[1]["sign"] == -1
    assert meta[0] == {"kind": "vo", "layer": 10, "head": 0, "rank": 0, "sign": 1, "sigma": pt["vo_s"][0, 0, 0].item()}
    assert sum(m["kind"] == "mlp" for m in meta) == 2 * 3 * 2
    with pytest.raises(ValueError):
        Lm.select_directions(pt, k_vo=7, k_mlp=3, both_signs=False)


def test_to_clip_space_matches_encode_path(clip):
    """Must equal sith's head: ln_post then proj, normalize, minus image mean, normalize."""
    v = torch.randn(5, 768)
    mean = torch.randn(512) * 0.1
    x = Lm.to_clip_space(clip, v, mean)
    ref = F.normalize(clip.visual.ln_post(v) @ clip.visual.proj, dim=-1) - mean
    assert x.shape == (5, 512)
    assert torch.allclose(x, F.normalize(ref, dim=-1), atol=1e-5)


def test_comp_recovers_planted_words():
    """A vector built from 2 known words must be labelled with exactly those words, fit close to 1."""
    torch.manual_seed(0)
    d = F.normalize(torch.randn(500, 512), dim=-1)
    x = F.normalize(0.7 * d[3] + 0.3 * d[42], dim=-1).unsqueeze(0)
    w, idx, fit = Lm.comp_label(x, d, sparsity=5, coh=0.0, batch_size=8)
    found = {j for a, j in zip(w[0].tolist(), idx[0].tolist()) if a > 1e-3}
    assert found == {3, 42}
    assert fit[0] > 0.999


def test_main_end_to_end_and_resume(tmp_path, clip):
    pt_dir = tmp_path / "dirs"; pt_dir.mkdir()
    torch.save(fake_pt(r=4), pt_dir / "m0.pt")
    words = [f"w{i}" for i in range(300)]
    emb = torch.randn(300, 512)
    sets = [f"directions_dir={pt_dir}", f"output.results_dir={tmp_path}", "inputs=[m0]",
            "label.k_vo=4", "label.k_main_vo=2", "label.k_mlp=4", "label.batch_size=16", "device=cpu"]
    res = Lm.main(["--config", "configs/phase2_label.yaml", "--set", *sets],
                  model=clip, dictionary_emb=emb, image_mean=torch.zeros(512), words=words)
    saved = json.loads((tmp_path / "labels_m0.json").read_text())
    assert len(saved["directions"]) == 2 * (12 * 4 + 4) * 2
    e = saved["directions"][0]
    assert 1 <= len(e["words"]) <= 5 and all(w in words for w in e["words"]) and 0 < e["fit"] <= 1
    assert saved["summary"]["vo"]["n"] == 2 * 12 * 4 * 2
    assert res["source"] == "m0"
    assert Lm.main(["--config", "configs/phase2_label.yaml", "--set", *sets],
                   model=clip, dictionary_emb=emb, image_mean=torch.zeros(512), words=words) is None
