"""Sanity checks for the Phase 2 image mean (CPU, random weights, fake images, no downloads)."""

import json

import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from src import image_mean as IM
from src import model as M


def fake_images(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    for _ in range(n):
        arr = (torch.rand(64, 64, 3, generator=g) * 255).to(torch.uint8).numpy()
        yield Image.fromarray(arr)


def test_batches_respects_cap_and_sizes():
    t = lambda img: torch.zeros(3, 4, 4)
    out = list(IM.batches(fake_images(10), t, batch_size=4, max_images=7))
    assert [b.shape[0] for b in out] == [4, 3]


def test_mean_embedding_matches_direct_computation():
    torch.manual_seed(0)
    model, _, pre, _ = M.load_clip("ViT-B-16-quickgelu", pretrained=None)
    imgs = list(fake_images(6))
    mean, m1, m2, n = IM.mean_embedding(model, IM.batches(iter(imgs), pre, 4, 6), "cpu")
    with torch.no_grad():
        direct = F.normalize(model.encode_image(torch.stack([pre(i) for i in imgs])), dim=-1).mean(0)
    assert n == 6 and mean.shape == (512,)
    assert torch.allclose(mean, direct, atol=1e-5)
    assert torch.allclose((m1 + m2) / 2, mean, atol=1e-6)   # equal halves average to the full mean


def test_image_mean_end_to_end(tmp_path):
    args = ["--config", "configs/phase2_image_mean.yaml", "--set", "model.pretrained=null", "device=cpu",
            "data.max_images=5", "data.batch_size=2", f"output.results_dir={tmp_path}/res",
            f"output.sith_data_dir={tmp_path}/data"]
    s = IM.main(args, images=fake_images(20))
    out = tmp_path / "data" / "models" / "ViT-B-16-quickgelu" / "None" / "image_mean.pt"
    assert s["n_images"] == 5 and out.exists() and torch.load(out).shape == (512,)
    assert -1.0 <= s["half_split_cosine"] <= 1.0
    (f,) = list((tmp_path / "res").glob("*.json"))
    json.loads(f.read_text())
    assert IM.main(args, images=fake_images(20)) is None     # resume: existing mean is not recomputed
