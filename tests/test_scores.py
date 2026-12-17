"""Sanity checks for Phase 2 scores (CPU, random weights, tiny stand-ins, no downloads)."""

import json

import pytest
import torch
import torch.nn.functional as F

from src import label as Lm
from src import model as M
from src import scores as S


@pytest.fixture(scope="module")
def clip():
    torch.manual_seed(0)
    model, _, _, tok = M.load_clip("ViT-B-16-quickgelu", pretrained=None)
    return model.eval(), tok


def test_classnames_file():
    n = S.load_classnames("configs/classnames.json", ["flowers", "eurosat", "cifar10", "cifar100", "dtd", "food101"])
    assert {k: len(v) for k, v in n.items()} == {"flowers": 102, "eurosat": 10, "cifar10": 10,
                                                   "cifar100": 100, "dtd": 47, "food101": 101}


def test_book_mean_matches_direct_and_chunks():
    e = torch.randn(1000, 16) * 3
    assert torch.allclose(S.book_mean(e, chunk=128), F.normalize(e, dim=-1).mean(0), atol=1e-6)


def test_max_sim_and_zscores():
    c = F.normalize(torch.randn(5, 8), dim=-1)
    x = torch.cat([c[2:3], -c[2:3]])
    s = S.max_sim(x, c)
    assert s.shape == (2,) and abs(s[0].item() - 1) < 1e-6 and s[1] < 1
    z = S.zscores(x, {"a": c}, {"a": (0.5, 0.25)})
    assert abs(z["a"][0].item() - 2.0) < 1e-5


def test_novelty_known_values():
    pre = torch.eye(8)[:3].unsqueeze(0)                  # span of e0, e1, e2
    v = torch.stack([torch.eye(8)[0], torch.eye(8)[5], F.normalize(torch.eye(8)[0] + torch.eye(8)[5], dim=0)]).unsqueeze(0)
    nov = S.novelty(v, pre)[0]
    assert torch.allclose(nov, torch.tensor([0.0, 1.0, 1 - 2 ** -0.5]), atol=1e-6)


def test_stability_sign_free():
    v = F.normalize(torch.randn(2, 4, 16), dim=-1)
    assert torch.allclose(S.stability(v, [-v, v]), torch.ones(2, 4), atol=1e-5)
    assert S.stability(v, [F.normalize(torch.randn(2, 4, 16), dim=-1)]).max() < 1


def test_sanity_rule():
    mk = lambda zf, ze: {"vo": {"z": {"flowers": zf, "eurosat": ze}}, "mlp": {"z": {"flowers": zf, "eurosat": ze}}}
    good = {"flowers": [mk(1.0, 0.1)] * 3, "eurosat": [mk(0.2, 2.0)] * 3}
    assert S.sanity(good, ["flowers", "eurosat"])["pass"]
    bad = {"flowers": [mk(1.0, 0.1), mk(0.1, 0.1), mk(1.0, 0.1)], "eurosat": [mk(0.2, 2.0)] * 3}
    r = S.sanity(bad, ["flowers", "eurosat"])
    assert not r["pass"] and r["checks"]["eurosat_names_vo"]["pass"]


def test_main_end_to_end(tmp_path, clip):
    """Fake deltas + labels for 2 targets x 2 seeds; checks files, ranges and the sanity output."""
    from tests.test_label import fake_pt
    model, tok = clip
    ddir = tmp_path / "dirs"; ddir.mkdir()
    words = [f"w{i}" for i in range(200)]
    emb = torch.randn(200, 512)
    inputs = {"flowers": ["f0", "f1"], "eurosat": ["e0", "e1"]}
    for stems in inputs.values():
        for s in stems:
            pt = fake_pt(L=6, r=4)
            torch.save(pt, ddir / f"{s}.pt")
            layers = pt["layers"]
            dj = {"vo": [{"layer": l, "head": h, "delta_norm": 1.0} for l in layers for h in range(12)],
                  "mlp": [{"layer": l, "delta_norm": 1.0} for l in layers]}
            (tmp_path / f"{s}.json").write_text(json.dumps(dj))
            Lm.main(["--config", "configs/phase2_label.yaml", "--set", f"directions_dir={ddir}",
                     f"output.results_dir={tmp_path}", f"inputs=[{s}]", "label.k_vo=4", "label.k_main_vo=2",
                     "label.k_mlp=4", "label.batch_size=64", "device=cpu"],
                    model=model, dictionary_emb=emb, image_mean=torch.zeros(512), words=words)
    sets = [f"directions_dir={ddir}", f"output.results_dir={tmp_path}", f"inputs={json.dumps(inputs)}",
            "scores.k_vo=4", "scores.k_main_vo=2", "scores.k_mlp=4", "scores.novelty_rank=8", "scores.n_random=200"]
    check = S.main(["--config", "configs/phase2_scores.yaml", "--set", *sets],
                   model=model, tokenizer=tok, dictionary_emb=emb, image_mean=torch.zeros(512))
    out = json.loads((tmp_path / "scores_f0.json").read_text())
    e = out["directions"]
    assert len(e) == 6 * (12 * 4 + 4)
    assert all(0 <= x["novelty"] <= 1 and 0 <= x["stability"] <= 1 for x in e)
    assert set(e[0]["z"]) == {"flowers", "eurosat", "cifar10", "cifar100", "dtd", "food101"}
    assert out["held_out"] == ["eurosat", "cifar10", "cifar100", "dtd", "food101"]
    assert sum(x["main"] for x in e if x["kind"] == "vo") == 6 * 12 * 2
    assert set(check["checks"]) == {"flowers_names_vo", "flowers_names_mlp", "eurosat_names_vo", "eurosat_names_mlp"}
    assert (tmp_path / "scores_sanity.json").exists()
