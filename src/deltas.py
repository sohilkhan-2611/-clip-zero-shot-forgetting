"""Phase 2, step 1: fine-tuning weight changes per attention head (VO) and per MLP, split by SVD.

Run:  python -m src.deltas --config configs/phase2_deltas_flowers.yaml [--set ...]

For every checkpoint and every trained block it computes
* the per-head value-output change  dVO_h = VO_h(fine-tuned) - VO_h(pretrained), and
* the MLP output-layer change       dW_mlp = W_c_proj(fine-tuned) - W_c_proj(pretrained),
then splits each change with SVD.

VO matrices come from the sith package (Gentile et al., CVPR 2026), exactly as its
scripts/decompose.py builds them with --fold-ln: MultiheadAttentionWithOV.from_torch_mha(
attn, ln=ln_1, center_weights=True). Matrices are in sith's right-multiplication form
(out = x @ W), so the RIGHT singular vectors (rows of V^H) are the output-side directions in
the residual stream: the ones sith labels with COMP. SVD is sith.linalg.svd (deterministic signs).

The MLP is not covered by sith. Its output layer is handled the same way: right-multiplication
form W = c_proj.weight.T (3072 x 768), written columns centred like sith centres W_O.
Limitation: dW of the output layer ignores the change in the MLP's input layer (c_fc); the GELU
between them means the two cannot be merged into one linear map.

Outputs
* results/<dir>/<experiment>_<checkpoint stem>.json : per head / block norms and spectra (small)
* <directions_dir>/<experiment>_<checkpoint stem>.pt : top-`rank` singular values and output
  directions, for label.py (large, so it goes next to the checkpoints, not into git)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src import model as M
from src.utils import load_config, run_metadata, save_json, set_seed


# ---------------------------------------------------------------- matrices

@torch.no_grad()
def vo_matrices(model, layers, fold_ln: bool = True, center: bool = True) -> torch.Tensor:
    """Per-head VO matrices built by sith. Shape (len(layers), heads, D, D), right-multiplication form."""
    from sith.modeling import MultiheadAttentionWithOV

    out = []
    for i in layers:
        block = M.visual_blocks(model)[i]
        attn = MultiheadAttentionWithOV.from_torch_mha(
            block.attn, ln=block.ln_1 if fold_ln else None, center_weights=center)
        out.append(attn.get_vo_matrix().detach().float().cpu())
    return torch.stack(out)


@torch.no_grad()
def mlp_out_matrices(model, layers, center: bool = True) -> torch.Tensor:
    """MLP output-layer matrices, shape (len(layers), hidden, D), right-multiplication form."""
    out = []
    for i in layers:
        w = M.visual_blocks(model)[i].mlp.c_proj.weight.detach().float().cpu()  # (D, hidden)
        if center:
            w = w - w.mean(dim=0, keepdim=True)  # same as sith's centring of W_O (written dim)
        out.append(w.T.contiguous())  # (hidden, D)
    return torch.stack(out)


# ---------------------------------------------------------------- analysis

def delta_svd(delta: torch.Tensor, rank: int | None):
    """sith.linalg.svd of a batch of changes. Returns (S, Vh): singular values and output directions."""
    import sith.linalg

    _, s, vh = sith.linalg.svd(delta, topk=rank)
    return s, vh


def spectrum_stats(s_full: torch.Tensor, ks=(1, 8, 32)) -> dict:
    """Energy share of the top-k directions and effective rank, for one vector of singular values."""
    e = s_full.double() ** 2
    total = e.sum()
    if total == 0:
        return {"top_energy": {str(k): 0.0 for k in ks}, "effective_rank": 0.0}
    p = e / total
    p = p[p > 0]
    erank = torch.exp(-(p * p.log()).sum()).item()  # Roy and Vetterli effective rank
    return {"top_energy": {str(k): (e[:k].sum() / total).item() for k in ks}, "effective_rank": erank}


def summarize(pre: torch.Tensor, ft: torch.Tensor, s_full: torch.Tensor) -> dict:
    """Norms of one matrix and its change, plus spectrum stats of the change."""
    d = ft - pre
    pre_norm = pre.norm().item()
    return {"delta_norm": d.norm().item(), "pre_norm": pre_norm,
            "relative_change": d.norm().item() / pre_norm if pre_norm else None,
            "sigma_top": s_full[:8].tolist(), **spectrum_stats(s_full)}


def analyse(pre_mats: torch.Tensor, ft_mats: torch.Tensor, rank: int):
    """For a stack (..., m, D) of matrices: per-matrix summaries and top-`rank` (S, Vh) of the change."""
    delta = ft_mats - pre_mats
    s_full = torch.linalg.svdvals(delta)          # all singular values, for energy stats
    s, vh = delta_svd(delta, rank)                # top directions, sith convention
    flat_pre, flat_ft = pre_mats.flatten(0, -3), ft_mats.flatten(0, -3)
    flat_s = s_full.flatten(0, -2)
    stats = [summarize(a, b, c) for a, b, c in zip(flat_pre, flat_ft, flat_s)]
    return stats, s, vh


# ---------------------------------------------------------------- main

def out_paths(cfg: dict, ckpt: str) -> tuple[Path, Path]:
    stem = f"{cfg['experiment']}_{Path(ckpt).stem}"
    return (Path(cfg["output"]["results_dir"]) / f"{stem}.json",
            Path(cfg["output"]["directions_dir"]) / f"{stem}.pt")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    set_seed(cfg["seed"])
    mcfg, dcfg = cfg["model"], cfg["deltas"]
    rank, k = dcfg["rank"], cfg["train_last_k_blocks"]

    model, _, _, _ = M.load_clip(mcfg["name"], mcfg["pretrained"], "cpu")
    n = len(M.visual_blocks(model))
    layers = list(range(n - k, n))
    M.freeze_for_finetune(model, k)
    pre_state = M.trainable_state_dict(model)
    pre_vo = vo_matrices(model, layers, dcfg["fold_ln"], dcfg["center"])
    pre_mlp = mlp_out_matrices(model, layers, dcfg["center"])

    last = None
    for ckpt in cfg["checkpoints"]:
        json_path, pt_path = out_paths(cfg, ckpt)
        if json_path.exists() and pt_path.exists() and cfg.get("resume", True):
            print(f"{Path(ckpt).stem}: already done, skipped")
            continue
        ft_state = torch.load(ckpt, map_location="cpu")
        if set(ft_state) != set(pre_state):
            raise KeyError(f"{ckpt}: trained tensors differ from train_last_k_blocks={k}")
        M.load_partial_state_dict(model, ft_state)
        ft_vo = vo_matrices(model, layers, dcfg["fold_ln"], dcfg["center"])
        ft_mlp = mlp_out_matrices(model, layers, dcfg["center"])
        M.load_partial_state_dict(model, pre_state)  # back to pretrained for the next checkpoint

        vo_stats, vo_s, vo_vh = analyse(pre_vo, ft_vo, rank)      # (L, H, r), (L, H, r, D)
        mlp_stats, mlp_s, mlp_vh = analyse(pre_mlp, ft_mlp, rank)  # (L, r), (L, r, D)
        heads = pre_vo.shape[1]
        out = {"config": cfg, "meta": run_metadata(), "checkpoint": ckpt, "layers": layers,
               "vo": [{"layer": layers[j // heads], "head": j % heads, **st} for j, st in enumerate(vo_stats)],
               "mlp": [{"layer": layers[j], **st} for j, st in enumerate(mlp_stats)]}
        save_json(out, json_path)
        pt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"layers": layers, "rank": rank, "convention": "sith right-multiplication; rows of vh are output directions",
                    "vo_s": vo_s, "vo_vh": vo_vh.half(), "mlp_s": mlp_s, "mlp_vh": mlp_vh.half()}, pt_path)
        tot_vo = sum(x["delta_norm"] ** 2 for x in out["vo"]) ** 0.5
        tot_mlp = sum(x["delta_norm"] ** 2 for x in out["mlp"]) ** 0.5
        print(f"{Path(ckpt).stem}: |dVO|={tot_vo:.3f} |dMLP_out|={tot_mlp:.3f}  wrote {json_path} and {pt_path}")
        last = out
    return last


if __name__ == "__main__":
    main()
