"""Phase 2, step 3: mean CLIP image embedding, as sith uses it to centre directions before labelling.

Run:  python -m src.image_mean --config configs/phase2_image_mean.yaml [--set ...]

Same computation as sith's scripts/compute_image_mean.py (Gentile et al., CVPR 2026, MIT):
stream pixparse/cc12m-wds, apply the model's eval transform, encode with normalize=True, average.
Our changes, so it fits on Colab and matches our model:
* a cap of data.max_images images, taken after a seeded streaming shuffle (sith uses all of CC12M);
* the model is ViT-B-16-quickgelu with OpenAI weights (plain ViT-B-16 builds the wrong activation);
* a sample-size check: cosine between the means of the first and second half of the images.

Writes the mean in sith's layout, <sith_data_dir>/models/<model>/<pretrained>/image_mean.pt,
and a small JSON summary to results/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from src import model as M
from src.utils import get_device, load_config, results_path, run_metadata, save_json, set_seed


def stream_images(dcfg: dict):
    """Seeded, shuffled stream of PIL images from the configured Hugging Face dataset."""
    import datasets

    ds = datasets.load_dataset(dcfg["source"], split="train", streaming=True)
    ds = ds.shuffle(seed=dcfg["shuffle_seed"], buffer_size=dcfg["shuffle_buffer"])
    return (row[dcfg["image_key"]] for row in ds)


def batches(images, transform, batch_size: int, max_images: int):
    """Transformed image batches, stopping after max_images images in total."""
    buf, total = [], 0
    for img in images:
        if total >= max_images:
            break
        buf.append(transform(img))
        total += 1
        if len(buf) == batch_size:
            yield torch.stack(buf)
            buf = []
    if buf:
        yield torch.stack(buf)


@torch.no_grad()
def mean_embedding(model, image_batches, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Mean of L2-normalised image embeddings (as sith), plus the means of the first and second half."""
    embeds = []
    for x in image_batches:
        e = model.encode_image(x.to(device))
        embeds.append(F.normalize(e.float(), dim=-1).cpu())
    if not embeds:
        raise ValueError("no images")
    e = torch.cat(embeds)
    half = len(e) // 2
    return e.mean(0), e[:half].mean(0), e[half:].mean(0), len(e)


def output_path(cfg: dict) -> Path:
    m = cfg["model"]
    return Path(cfg["output"]["sith_data_dir"]) / "models" / m["name"] / str(m["pretrained"]) / "image_mean.pt"


def main(argv=None, images=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.set)
    set_seed(cfg["seed"])
    device = get_device(cfg.get("device", "auto"))
    mcfg, dcfg = cfg["model"], cfg["data"]

    out = output_path(cfg)
    if out.exists() and cfg.get("resume", True):
        print(f"{out} exists, skipped")
        return None

    model, _, preprocess_val, _ = M.load_clip(mcfg["name"], mcfg["pretrained"], device)
    images = images if images is not None else stream_images(dcfg)
    mean, m1, m2, n = mean_embedding(model, batches(images, preprocess_val, dcfg["batch_size"], dcfg["max_images"]), device)

    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(mean, out)
    summary = {"config": cfg, "meta": run_metadata(), "output": str(out), "n_images": n,
               "mean_norm": mean.norm().item(),
               "half_split_cosine": F.cosine_similarity(m1, m2, dim=0).item(),
               "half_split_rel_diff": ((m1 - m2).norm() / mean.norm()).item()}
    save_json(summary, results_path(cfg))
    print(f"n={n} |mean|={summary['mean_norm']:.4f} half-split cosine={summary['half_split_cosine']:.6f}  wrote {out}")
    return summary


if __name__ == "__main__":
    main()
