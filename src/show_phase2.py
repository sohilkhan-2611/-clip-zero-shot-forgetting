"""Short summaries of saved Phase 2 results, for notebook sections that ran before logs were kept.
Reads only files in results/ (and file sizes on Drive); computes nothing new."""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path


def _load(path):
    with open(path) as f:
        return json.load(f)


def deltas(results_dir: str, target: str) -> None:
    for p in sorted(glob.glob(f"{results_dir}/deltas_{target}_*seed*.json")):
        d = _load(p)
        vo = sum(x["delta_norm"] ** 2 for x in d["vo"]) ** 0.5
        mlp = sum(x["delta_norm"] ** 2 for x in d["mlp"]) ** 0.5
        print(f"{Path(p).stem}: |dVO|={vo:.3f} |dMLP_out|={mlp:.3f}")


def concept_book(dict_txt: str, dict_pt: str) -> None:
    n = sum(1 for _ in open(dict_txt)) if os.path.exists(dict_txt) else None
    size = os.path.getsize(dict_pt) / 1e9 if os.path.exists(dict_pt) else None
    print(f"words: {n}  encoded file: {dict_pt} ({size:.2f} GB)" if size else f"words: {n}  encoded file missing")


def image_mean(results_dir: str) -> None:
    for p in sorted(glob.glob(f"{results_dir}/image_mean_*.json")):
        d = _load(p)
        print(f"{Path(p).name}: n={d['n_images']} |mean|={d['mean_norm']:.4f} "
              f"half-split cosine={d['half_split_cosine']:.6f}")


def coverage(results_dir: str) -> None:
    files = sorted(glob.glob(f"{results_dir}/coverage_*.json"))
    if not files:
        print("no coverage file"); return
    d = _load(files[-1])
    print(f"from {Path(files[-1]).name}")
    for key, c in d["coverage"].items():
        for part in ("all_blocks", "last_block"):
            vals = "  ".join(f"top{k} {100 * v:3.0f}%" for k, v in c[part].items())
            print(f"{key:12s} {part:10s} {vals}")


def labels(results_dir: str) -> None:
    for p in sorted(glob.glob(f"{results_dir}/labels_*.json")):
        d = _load(p)
        s, e = d["summary"], d["directions"]
        last = max(d["layers"])
        print(f"{d['source']}: {len(e)} directions, fit VO {s['vo']['mean_fit_main_k']:.3f} "
              f"MLP {s['mlp']['mean_fit_main_k']:.3f}")
        top = sorted([x for x in e if x["rank"] == 0 and x["sign"] == 1 and x["layer"] == last],
                     key=lambda x: -x["sigma"])[:3]
        for x in top:
            head = f" h{x['head']}" if "head" in x else ""
            print(f"   {x['kind']} L{x['layer']}{head} sigma={x['sigma']:.3f}: {', '.join(x['words'])}")


def scores(results_dir: str) -> None:
    for p in sorted(glob.glob(f"{results_dir}/scores_deltas_*.json")):
        d = _load(p)
        sv, sm = d["summary"]["vo"], d["summary"]["mlp"]
        print(f"{d['source']}: relevance VO {sv['relevance']:+.2f} MLP {sm['relevance']:+.2f} | "
              f"overlap VO {sv['overlap']:+.2f} MLP {sm['overlap']:+.2f} | "
              f"novelty VO {sv['novelty']:.2f} MLP {sm['novelty']:.2f}")
    p = Path(results_dir) / "scores_sanity.json"
    if p.exists():
        d = _load(p)
        for key, c in d["checks"].items():
            print(f"sanity {key}: {'PASS' if c['pass'] else 'FAIL'}")
        print("sanity check:", "PASS" if d["pass"] else "FAIL")
