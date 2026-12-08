"""Phase 2, step 4: name the weight-change directions with words (COMP over the ConceptNet concept book).

Run:  python -m src.label --config configs/phase2_label.yaml [--set ...]

Method, as sith's scripts/decompose.py (Gentile et al., CVPR 2026, MIT), defaults kept:
* a direction v (768-dim, residual stream) is mapped to CLIP space with the frozen head:
  x = normalize(proj(ln_post(v))); x = normalize(x - image_mean)
* the concept book is normalized, mean-centred and normalized again
* COMP with coherence 0.3, 5 words, non-negative weights (method "comp-0.3", sparsity 5).
Our changes:
* the directions are those of the weight CHANGE (from src.deltas), not of the pretrained weights;
* VO: top k_vo directions per head; MLP output layer: top k_mlp per block;
* optionally both signs of each direction. The SVD sign is only a convention (sith fixes it so the
  largest entry of u is positive), and a change sigma * u v^T writes +v for some inputs and -v for others.
* a fit score per direction: cosine between x and its 5-word reconstruction (1 = fully explained).

Inputs: <directions_dir>/<stem>.pt from src.deltas, and in <sith_data_dir>/models/<model>/<pretrained>/:
dictionaries/<dictionary>.pt and image_mean.pt; word list <sith_data_dir>/dictionaries/<dictionary>.txt.
Writes results/phase2/labels_<stem>.json. Needs a GPU for the full concept book (1.35M words).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from src import model as M
from src.utils import get_device, load_config, run_metadata, save_json, set_seed


# ---------------------------------------------------------------- inputs

def prepare_dictionary(emb: torch.Tensor) -> torch.Tensor:
    """sith: normalize, subtract the mean word, normalize again."""
    d = F.normalize(emb.float(), dim=-1)
    d = d - d.mean(dim=0)
    return F.normalize(d, dim=-1)


def load_words(path: str | Path) -> list[str]:
    """Same reading as sith's encode_dictionary.py, so row i of the .pt is word i."""
    with open(path) as f:
        return f.read().splitlines()


def select_directions(pt: dict, k_vo: int, k_mlp: int, both_signs: bool):
    """Flatten the saved top directions into (N, D) plus one metadata dict per row."""
    layers = pt["layers"]
    vo_vh, vo_s = pt["vo_vh"].float(), pt["vo_s"].float()       # (L, H, r, D), (L, H, r)
    mlp_vh, mlp_s = pt["mlp_vh"].float(), pt["mlp_s"].float()   # (L, r, D), (L, r)
    if k_vo > vo_vh.shape[-2] or k_mlp > mlp_vh.shape[-2]:
        raise ValueError(f"k_vo={k_vo}, k_mlp={k_mlp} but only {vo_vh.shape[-2]} directions were saved")
    signs = (1, -1) if both_signs else (1,)
    vecs, meta = [], []
    for li, layer in enumerate(layers):
        for h in range(vo_vh.shape[1]):
            for r in range(k_vo):
                for sg in signs:
                    vecs.append(sg * vo_vh[li, h, r])
                    meta.append({"kind": "vo", "layer": layer, "head": h, "rank": r, "sign": sg,
                                 "sigma": vo_s[li, h, r].item()})
        for r in range(k_mlp):
            for sg in signs:
                vecs.append(sg * mlp_vh[li, r])
                meta.append({"kind": "mlp", "layer": layer, "rank": r, "sign": sg,
                             "sigma": mlp_s[li, r].item()})
    return torch.stack(vecs), meta


@torch.no_grad()
def to_clip_space(model, v: torch.Tensor, image_mean: torch.Tensor) -> torch.Tensor:
    """sith decompose.py: x = normalize(proj(ln_post(v))), then centre on the image mean and normalize."""
    vis = model.visual
    x = vis.ln_post(v.to(vis.proj.dtype)) @ vis.proj
    x = F.normalize(x.float(), dim=-1)
    x = x - image_mean.float().to(x.device)
    return F.normalize(x, dim=-1)


# ---------------------------------------------------------------- labelling

@torch.no_grad()
def comp_label(x: torch.Tensor, dictionary: torch.Tensor, sparsity: int, coh: float, batch_size: int):
    """COMP codes per row of x. Returns weights (N, s), word indices (N, s), fit cosine (N,)."""
    from sith.sdl import coherent_orthogonal_matching_pursuit as comp

    weights, indices, fit = [], [], []
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size].to(dictionary.device)
        codes = comp(xb, dictionary, max_sparsity=sparsity, coh=coh, positive=True)
        w, idx = torch.topk(codes, k=sparsity, dim=-1)                # as sith
        recon = codes @ dictionary
        weights.append(w.cpu()); indices.append(idx.cpu())
        fit.append(F.cosine_similarity(recon, xb, dim=-1).cpu())
    return torch.cat(weights), torch.cat(indices), torch.cat(fit)


def build_entries(meta: list[dict], weights, indices, fit, words: list[str]) -> list[dict]:
    """One entry per direction; words with zero weight (unused by non-negative COMP) are dropped."""
    out = []
    for m, w, idx, f in zip(meta, weights.tolist(), indices.tolist(), fit.tolist()):
        kept = [(words[j], round(a, 4)) for a, j in zip(w, idx) if a > 0]
        out.append({**m, "words": [k for k, _ in kept], "weights": [a for _, a in kept], "fit": round(f, 4)})
    return out


def summarise(entries: list[dict], k_main: dict) -> dict:
    """Mean fit per kind, for the main k (32 VO / all MLP) and for all labelled directions."""
    res = {}
    for kind in ("vo", "mlp"):
        e = [x for x in entries if x["kind"] == kind]
        main = [x for x in e if x["rank"] < k_main[kind]]
        res[kind] = {"n": len(e), "mean_fit_all": sum(x["fit"] for x in e) / max(len(e), 1),
                     "mean_fit_main_k": sum(x["fit"] for x in main) / max(len(main), 1)}
    return res


# ---------------------------------------------------------------- main

def sith_paths(cfg: dict) -> dict:
    root, m, d = Path(cfg["sith_data_dir"]), cfg["model"], cfg["label"]["dictionary"]
    mdir = root / "models" / m["name"] / str(m["pretrained"])
    return {"dict_pt": mdir / "dictionaries" / f"{d}.pt", "image_mean": mdir / "image_mean.pt",
            "words": root / "dictionaries" / f"{d}.txt"}


def main(argv=None, model=None, dictionary_emb=None, image_mean=None, words=None):
    """The keyword arguments let tests pass small stand-ins instead of the files on Drive."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    set_seed(cfg["seed"])
    device = get_device(cfg.get("device", "auto"))
    lc = cfg["label"]
    todo = []
    for stem in cfg["inputs"]:
        out = Path(cfg["output"]["results_dir"]) / f"labels_{stem}.json"
        if out.exists() and cfg.get("resume", True):
            print(f"{stem}: already labelled, skipped")
        else:
            todo.append((stem, out))
    if not todo:
        return None

    paths = sith_paths(cfg)
    if model is None:
        model, _, _, _ = M.load_clip(cfg["model"]["name"], cfg["model"]["pretrained"], "cpu")
    model = model.eval()   # pretrained head; ln_post and proj were frozen in fine-tuning, so they are the same
    if dictionary_emb is None:
        dictionary_emb = torch.load(paths["dict_pt"], map_location="cpu")
    if image_mean is None:
        image_mean = torch.load(paths["image_mean"], map_location="cpu")
    if words is None:
        words = load_words(paths["words"])
    if len(words) != len(dictionary_emb):
        raise ValueError(f"{len(words)} words but {len(dictionary_emb)} embeddings")
    dictionary = prepare_dictionary(dictionary_emb).to(device)
    del dictionary_emb

    last = None
    for stem, out in todo:
        pt = torch.load(Path(cfg["directions_dir"]) / f"{stem}.pt", map_location="cpu")
        v, meta = select_directions(pt, lc["k_vo"], lc["k_mlp"], lc["both_signs"])
        x = to_clip_space(model, v, image_mean)
        w, idx, fit = comp_label(x, dictionary, lc["sparsity"], lc["coh"], lc["batch_size"])
        entries = build_entries(meta, w, idx, fit, words)
        summary = summarise(entries, {"vo": lc["k_main_vo"], "mlp": lc["k_mlp"]})
        res = {"config": cfg, "meta": run_metadata(), "source": stem, "layers": pt["layers"],
               "summary": summary, "directions": entries}
        save_json(res, out)
        top = [e for e in entries if e["rank"] == 0 and e["sign"] == 1 and e["layer"] == max(pt["layers"])]
        top = sorted(top, key=lambda e: -e["sigma"])[:3]
        print(f"{stem}: {len(entries)} directions, fit VO {summary['vo']['mean_fit_main_k']:.3f} "
              f"MLP {summary['mlp']['mean_fit_main_k']:.3f}  wrote {out}")
        for e in top:
            print(f"   {e['kind']} L{e['layer']}{' h' + str(e['head']) if 'head' in e else ''} "
                  f"sigma={e['sigma']:.3f}: {', '.join(e['words'])}")
        last = res
    return last


if __name__ == "__main__":
    main()
