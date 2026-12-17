"""Phase 2, step 5: scores per weight-change direction, plus the sanity check that ends Phase 2.

Run:  python -m src.scores --config configs/phase2_scores.yaml [--set ...]

Four scores per direction (our own design; ideas from SITH, Gentile et al. CVPR 2026, and SAE-FT, Morelli et al. 2026):
* sigma        strength of the direction in the weight change (and its share of ||dW||^2).
* relevance    how much the direction points at the fine-tuning task's class names, minus how much it
               points at the held-out datasets' class names (contrastive).
* novelty      1 - length of the direction's projection onto the pretrained matrix's top singular
               directions (weight space): 0 = the pretrained head already wrote this, about 0.71 = random.
* overlap      how much the direction points at the held-out datasets' class names. Hypothesis for
               Phase 3: directions with high overlap and high sigma drive forgetting.
Two quality checks (not predictors): fit (from src.label) and cross-seed stability (weight space).

Class-name similarity uses the same CLIP space as COMP: direction -> ln_post -> proj -> normalize ->
minus image mean -> normalize (src.label.to_clip_space); class names are encoded as bare words, like
sith's concept book, and centred with the concept-book mean. Raw max similarities are not comparable
across name lists of different size (best of 102 > best of 10 even by chance), so every similarity is
turned into a z-score against random directions pushed through the same pipeline.

Needs no GPU. Writes results/phase2/scores_<stem>.json per model and scores_sanity.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from src import deltas as Dm
from src import label as Lm
from src import model as M
from src.utils import load_config, run_metadata, save_json, set_seed


# ---------------------------------------------------------------- class names in CLIP space

def load_classnames(path: str | Path, datasets: list[str]) -> dict[str, list[str]]:
    with open(path) as f:
        names = json.load(f)
    return {d: names[d] for d in datasets}


def book_mean(dictionary_emb: torch.Tensor, chunk: int = 200_000) -> torch.Tensor:
    """Mean of the L2-normalised concept book, the vector sith subtracts (chunked to save memory)."""
    total = torch.zeros(dictionary_emb.shape[1], dtype=torch.float64)
    for i in range(0, len(dictionary_emb), chunk):
        total += F.normalize(dictionary_emb[i:i + chunk].float(), dim=-1).sum(0).double()
    return (total / len(dictionary_emb)).float()


@torch.no_grad()
def encode_names(model, tokenizer, names: list[str], mean: torch.Tensor) -> torch.Tensor:
    """Bare class names as sith's concept book: encode, normalize, minus book mean, normalize."""
    e = model.encode_text(tokenizer(names), normalize=False).float()
    e = F.normalize(e, dim=-1) - mean
    return F.normalize(e, dim=-1)


def max_sim(x: torch.Tensor, names_emb: torch.Tensor) -> torch.Tensor:
    """Best cosine between each row of x and any class name. (N, 512) x (C, 512) -> (N,)."""
    return (x @ names_emb.T).max(dim=-1).values


def random_unit(n: int, dim: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(n, dim, generator=g), dim=-1)


def null_stats(x_random: torch.Tensor, names: dict[str, torch.Tensor]) -> dict[str, tuple[float, float]]:
    """Mean and std of the best class-name similarity for random directions, per dataset."""
    out = {}
    for d, c in names.items():
        s = max_sim(x_random, c)
        out[d] = (s.mean().item(), s.std().item())
    return out


def zscores(x: torch.Tensor, names: dict[str, torch.Tensor], null: dict) -> dict[str, torch.Tensor]:
    return {d: (max_sim(x, c) - null[d][0]) / null[d][1] for d, c in names.items()}


# ---------------------------------------------------------------- weight-space scores

def novelty(v: torch.Tensor, pre_vh: torch.Tensor) -> torch.Tensor:
    """1 - ||projection of v onto the span of pre_vh's rows||. v (..., k, D), pre_vh (..., r, D) -> (..., k)."""
    proj = torch.einsum("...kd,...rd->...kr", F.normalize(v.float(), dim=-1), pre_vh.float())
    return (1 - proj.norm(dim=-1)).clamp(min=0)


def stability(v: torch.Tensor, others: list[torch.Tensor]) -> torch.Tensor:
    """Mean over other seeds of the best |cosine| with any of their directions in the same head/block.
    v (..., k, D), each other (..., k, D) -> (..., k). Sign-free, since the SVD sign is a convention."""
    v = F.normalize(v.float(), dim=-1)    # saved directions are float16, so renormalise
    vals = [torch.einsum("...kd,...jd->...kj", v, F.normalize(o.float(), dim=-1)).abs().max(dim=-1).values.clamp(max=1)
            for o in others]
    return torch.stack(vals).mean(0)


def pretrained_directions(model, layers, dcfg: dict, rank: int):
    """Top-`rank` right singular vectors of the pretrained VO and MLP-output matrices (same recipe as deltas)."""
    _, vo_vh = Dm.delta_svd(Dm.vo_matrices(model, layers, dcfg["fold_ln"], dcfg["center"]), rank)
    _, mlp_vh = Dm.delta_svd(Dm.mlp_out_matrices(model, layers, dcfg["center"]), rank)
    return vo_vh, mlp_vh


# ---------------------------------------------------------------- per model

def weighted_mean(values: list[float], weights: list[float]) -> float:
    return sum(v * w for v, w in zip(values, weights)) / max(sum(weights), 1e-12)


def score_model(pt: dict, labels: dict, deltas_json: dict, others: list[dict], pre: tuple,
                model, image_mean, names: dict, null: dict, target: str, sc: dict) -> dict:
    """All scores for one fine-tuned model. Entries follow src.label's order (one per direction, signs merged)."""
    k_vo, k_mlp = sc["k_vo"], sc["k_mlp"]
    held_out = [d for d in names if d != target]
    v, meta = Lm.select_directions(pt, k_vo, k_mlp, both_signs=True)
    lab = labels["directions"]
    if len(lab) != len(meta) or any((a["kind"], a["layer"], a.get("head"), a["rank"], a["sign"]) !=
                                    (b["kind"], b["layer"], b.get("head"), b["rank"], b["sign"]) for a, b in zip(lab, meta)):
        raise ValueError("labels file does not match the directions (different k or order)")

    z = zscores(Lm.to_clip_space(model, v, image_mean), names, null)          # per signed direction
    z = {d: t.view(-1, 2).max(dim=1).values for d, t in z.items()}          # either sign touches it

    layers = pt["layers"]
    nov = {"vo": novelty(pt["vo_vh"][:, :, :k_vo], pre[0]), "mlp": novelty(pt["mlp_vh"][:, :k_mlp], pre[1])}
    stab = {"vo": stability(pt["vo_vh"][:, :, :k_vo], [o["vo_vh"][:, :, :k_vo] for o in others]),
            "mlp": stability(pt["mlp_vh"][:, :k_mlp], [o["mlp_vh"][:, :k_mlp] for o in others])} if others else None
    norms = {("vo", x["layer"], x["head"]): x["delta_norm"] for x in deltas_json["vo"]}
    norms.update({("mlp", x["layer"], None): x["delta_norm"] for x in deltas_json["mlp"]})

    entries = []
    for i in range(0, len(meta), 2):
        m, pos, neg = meta[i], lab[i], lab[i + 1]
        j = i // 2
        li, kind, h = layers.index(m["layer"]), m["kind"], m.get("head")
        idx = (li, h, m["rank"]) if kind == "vo" else (li, m["rank"])
        zd = {d: round(z[d][j].item(), 3) for d in names}
        overlap = sum(zd[d] for d in held_out) / len(held_out)
        e = {"kind": kind, "layer": m["layer"], **({"head": h} if kind == "vo" else {}), "rank": m["rank"],
             "main": kind == "mlp" or m["rank"] < sc["k_main_vo"],
             "sigma": round(m["sigma"], 6),
             "sigma_share": round(m["sigma"] ** 2 / norms[(kind, m["layer"], h)] ** 2, 5),
             "relevance": round(zd[target] - overlap, 3),
             "novelty": round(nov[kind][idx].item(), 4),
             "overlap": round(overlap, 3),
             "z": zd,
             "fit": {"pos": pos["fit"], "neg": neg["fit"]},
             "stability": round(stab[kind][idx].item(), 4) if stab else None,
             "words": {"pos": pos["words"], "neg": neg["words"]}}
        entries.append(e)
    return {"entries": entries, "summary": summarise(entries, list(names), target)}


def summarise(entries: list[dict], datasets: list[str], target: str) -> dict:
    """sigma^2-weighted means over the main directions, per kind."""
    out = {}
    for kind in ("vo", "mlp"):
        e = [x for x in entries if x["kind"] == kind and x["main"]]
        w = [x["sigma"] ** 2 for x in e]
        res = {"n_main": len(e)}
        for key in ("relevance", "novelty", "overlap"):
            res[key] = weighted_mean([x[key] for x in e], w)
        res["z"] = {d: weighted_mean([x["z"][d] for x in e], w) for d in datasets}
        if e and e[0]["stability"] is not None:
            res["stability"] = weighted_mean([x["stability"] for x in e], w)
        out[kind] = res
    return out


# ---------------------------------------------------------------- sanity check

def sanity(summaries: dict[str, list[dict]], checks: list[str]) -> dict:
    """Pass rule (fixed before the run): on its own class names, the matching model's sigma^2-weighted z
    beats the other model's (same seed) and random (z = 0), in every seed; per kind."""
    targets = list(summaries)
    res = {"rule": "matching model z > other model z (same seed) and > 0 on its own class names, all seeds, per kind",
           "checks": {}}
    for d in checks:
        other = [t for t in targets if t != d][0]
        for kind in ("vo", "mlp"):
            own = [s[kind]["z"][d] for s in summaries[d]]
            oth = [s[kind]["z"][d] for s in summaries[other]]
            ok = all(a > b and a > 0 for a, b in zip(own, oth))
            res["checks"][f"{d}_names_{kind}"] = {"own_model_z": own, "other_model_z": oth, "pass": ok}
    res["pass"] = all(c["pass"] for c in res["checks"].values())
    return res


# ---------------------------------------------------------------- main

def main(argv=None, model=None, tokenizer=None, dictionary_emb=None, image_mean=None):
    """The keyword arguments let tests pass small stand-ins instead of the files on Drive."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)
    set_seed(cfg["seed"])
    sc, res_dir = cfg["scores"], Path(cfg["output"]["results_dir"])

    paths = Lm.sith_paths({"sith_data_dir": cfg["sith_data_dir"], "model": cfg["model"],
                           "label": {"dictionary": cfg["dictionary"]}})
    if model is None:
        model, _, _, tokenizer = M.load_clip(cfg["model"]["name"], cfg["model"]["pretrained"], "cpu")
    model = model.eval()
    if image_mean is None:
        image_mean = torch.load(paths["image_mean"], map_location="cpu")
    if dictionary_emb is None:
        dictionary_emb = torch.load(paths["dict_pt"], map_location="cpu")
    mean = book_mean(dictionary_emb)
    del dictionary_emb

    datasets = cfg["datasets"]
    names = {d: encode_names(model, tokenizer, n, mean) for d, n in load_classnames(cfg["classnames"], datasets).items()}
    x_rand = Lm.to_clip_space(model, random_unit(sc["n_random"], model.visual.proj.shape[0], cfg["seed"]), image_mean)
    null = null_stats(x_rand, names)

    n = len(M.visual_blocks(model))
    layers = list(range(n - cfg["train_last_k_blocks"], n))
    pre = pretrained_directions(model, layers, cfg["deltas"], sc["novelty_rank"])
    rand_v = random_unit(1000, pre[0].shape[-1], cfg["seed"] + 1)
    baseline = {"novelty_random": novelty(rand_v.unsqueeze(0), pre[0][-1, 0].unsqueeze(0)).mean().item(),
                "null_best_sim": {d: {"mean": a, "std": b} for d, (a, b) in null.items()}}

    summaries = {}
    for target, stems in cfg["inputs"].items():
        pts = {s: torch.load(Path(cfg["directions_dir"]) / f"{s}.pt", map_location="cpu") for s in stems}
        summaries[target] = []
        for s in stems:
            labels = json.loads((res_dir / f"labels_{s}.json").read_text())
            dj = json.loads((res_dir / f"{s}.json").read_text())
            others = [pts[o] for o in stems if o != s]
            out = score_model(pts[s], labels, dj, others, pre, model, image_mean, names, null, target, sc)
            res = {"config": cfg, "meta": run_metadata(), "source": s, "target": target,
                   "held_out": [d for d in datasets if d != target], "baselines": baseline,
                   "summary": out["summary"], "directions": out["entries"]}
            save_json(res, res_dir / f"scores_{s}.json")
            summaries[target].append(out["summary"])
            sv, sm = out["summary"]["vo"], out["summary"]["mlp"]
            print(f"{s}: relevance VO {sv['relevance']:+.2f} MLP {sm['relevance']:+.2f} | overlap VO {sv['overlap']:+.2f} "
                  f"MLP {sm['overlap']:+.2f} | novelty VO {sv['novelty']:.2f} MLP {sm['novelty']:.2f} "
                  f"(random {baseline['novelty_random']:.2f}) | stability VO {sv.get('stability', float('nan')):.2f}")

    check = sanity(summaries, [d for d in cfg["sanity_names"] if d in summaries])
    save_json({"config": cfg, "meta": run_metadata(), **check}, res_dir / "scores_sanity.json")
    for key, c in check["checks"].items():
        print(f"sanity {key}: own {['%.2f' % a for a in c['own_model_z']]} other {['%.2f' % b for b in c['other_model_z']]} "
              f"-> {'PASS' if c['pass'] else 'FAIL'}")
    print("sanity check:", "PASS" if check["pass"] else "FAIL")
    return check


if __name__ == "__main__":
    main()
