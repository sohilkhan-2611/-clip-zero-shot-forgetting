# CLIP zero-shot forgetting via interpretable weight directions

Research code for **"Predicting and Reducing Zero-Shot Forgetting in CLIP Fine-Tuning via Semantically Interpretable Weight Directions"** (M.Sc. project, TU Darmstadt).

Question: can semantic labels of fine-tuning delta directions, obtained without data, predict and reduce zero-shot forgetting in CLIP?

Status: **Phases 0 (setup), 1 (pilot) and 2 (decompose and score) done.** Details in `PROGRESS.md`.

## Results so far (Phase 1 pilot)

OpenAI CLIP ViT-B/16, last 6 visual blocks fine-tuned (recipe of Liao et al.), 3 seeds per target. For each component (attention VO, attention QK, MLP, LayerNorm) we revert only its update, or keep only its update. Forgetting is the average drop in zero-shot accuracy on the five other datasets (Flowers102 or EuroSAT, CIFAR-10, CIFAR-100, DTD, Food101), in points; negative means slightly better than the original model. Mean over 3 seeds.

| Target | Fine-tuned acc (gain) | Forgetting | Forgetting after reverting MLP | Target acc lost by reverting MLP | VO only: gain kept / forgetting |
|---|---|---|---|---|---|
| Flowers102 | 97.1 (+27.9) | 2.1 | -0.2 | 11.4 | 46% / -0.1 |
| EuroSAT | 98.3 (+42.6) | 3.8 | -0.3 | 1.5 | 92% / -0.1 |

* The MLP updates cause almost all of the forgetting in both cases.
* How much task accuracy they carry depends on the task: 11.4 points on Flowers102, 1.5 on EuroSAT.
* The VO updates alone keep part of the gain with no forgetting. QK and LayerNorm updates have little effect.
* Gain recovery matches Liao et al. Table 1 (B/16, Flowers102): VO 45.9% vs 43.8%, MLP 80.6% vs 80.8%.

Full tables (all 10 conditions, per dataset, with standard deviations): `results/phase1/summary_components_flowers.json` and `summary_components_eurosat.json`.

## Results so far (Phase 2: decompose and score)

Each fine-tuning change (72 attention heads as VO matrices, 6 MLP output layers) is split by SVD (sith), each direction is labelled with up to 5 ConceptNet words (COMP, sith defaults) and scored: strength (sigma), relevance to the task's class names, novelty versus the pretrained head, and overlap with the held-out datasets' class names. Class-name similarities are z-scores against random directions.

* Sanity check passed: on Flowers102 names the Flowers102 models score z 3.4 to 3.6 against 1.1 to 1.2 for the EuroSAT models; on EuroSAT names 3.8 to 4.2 against 0.7 to 0.8 (all seeds, VO and MLP).
* Attention changes mostly reuse pretrained directions (novelty 0.23 to 0.24); MLP changes are mostly new (about 0.66, random 0.71).
* The strongest EuroSAT MLP direction reads "permanent" on one side and "annual" on the other, matching its classes PermanentCrop and AnnualCrop.

Files: `results/phase2/scores_*.json` (every direction with words and scores), `scores_sanity.json`, `labels_*.json`, `coverage_*.json`. Caveats in `PROGRESS.md`.

## Layout

```
configs/      one YAML per experiment
src/
  utils.py      config loading with CLI overrides, seeds, JSON results with run metadata
  model.py      open_clip loading, frozen text anchors, logits, freezing, partial checkpoints
  data.py       datasets via clip_benchmark (same classnames and prompts as the published OpenCLIP table)
  evaluate.py   zero-shot accuracy, loss, correct-class margin; comparison with published values   (Phase 0)
  finetune.py   fine-tune the last k visual blocks with frozen class-text anchors                  (Phase 0)
  components.py revert / retain VO, QK, MLP, LayerNorm updates (Liao et al. bias conventions)      (Phase 1)
  runner.py     Colab helpers: checkpoint checks, Drive to repo result sync, failing-fast shell runs
  aggregate_phase1.py  mean and std over seeds, Markdown table                                     (Phase 1)
  deltas.py     per-head VO and MLP-output changes, SVD (sith)                                      (Phase 2)
  image_mean.py CLIP image mean on a CC12M sample (sith's method)                                   (Phase 2)
  label.py      COMP labels for change directions (sith)                                            (Phase 2)
  scores.py     sigma, relevance, novelty, overlap; fit and stability checks; sanity check          (Phase 2)
  show_phase2.py  summaries of saved Phase 2 results for the notebook                               (Phase 2)
notebooks/    Colab runners and plotting notebooks
results/      JSON outputs written by scripts, never edited by hand (results/phase0/smoke/ holds a 256-image smoke test, not a result)
tests/        CPU sanity checks (random weights, no downloads)
```

Later phases add `intervene.py`, `predict.py`.

## Usage

```bash
pip install -e .[dev]
pytest -q                                                        # sanity checks, CPU
python -m src.evaluate --config configs/eval_zeroshot_vitb16.yaml
python -m src.finetune --config configs/finetune_flowers_vitb16.yaml --set seed=1
python -m src.components --config configs/phase1_components_flowers.yaml --set checkpoints=[path/to/finetune_flowers_vitb16_seed0.pt]
python -m src.aggregate_phase1 --inputs 'results/phase1/components_flowers_*.json' --out results/phase1/summary_components_flowers.json
```

Any config value can be overridden with `--set key.sub=value`. Every run fixes its seed and writes a timestamped JSON (config, versions, git commit, metrics) to `results/`.
On Colab use `notebooks/00_phase0_colab_runner.ipynb` (Phase 0), `notebooks/01_phase1_colab_runner.ipynb` (Phase 1) and `notebooks/02_phase2_colab_runner.ipynb` (Phase 2).

## Notes

* Fine-tuning checkpoints store only the trained tensors (the last k visual blocks), which is all later phases need to build weight deltas.
* Fine-tuning follows Liao et al. (TMLR 2026, Sec. 4 and App. A): OpenAI ViT-B/16 with QuickGELU (`ViT-B-16-quickgelu`), final six visual blocks trainable, final visual LayerNorm, projection, text tower and logit scale frozen, lr 1e-5, batch 48, 5 epochs, Flowers102 train + val, evaluation on a seed-0 sample of 2,000 test images.
* Settings Liao et al. do not state (optimizer, weight decay, warmup, schedule, augmentation) are marked `[ours]` in the configs.
* EuroSAT has no official split; like Liao et al. we use a seed-0 random permutation and an 80/20 division. The RNG is ours, so the exact images differ, and the comparison with the published zero-shot number is approximate.
* Each fine-tune evaluates the untouched model and the tuned model on the same fixed images and writes gain and forgetting to the JSON `summary`.

## Credits

This project builds directly on:

* **SITH**, Gentile et al., CVPR 2026: weight SVD and COMP concept labelling (the `sith` package is reused, not reimplemented, from Phase 2 on).
* **Liao et al.**, TMLR 2026: reversion and retention of CLIP fine-tuning deltas; our fine-tuning setup follows their recipe.
* **SAE-FT**, Morelli et al., 2026: evaluation protocol and sets used in Phase 5; idea behind the novelty score (added versus pretrained features).
* [open_clip](https://github.com/mlfoundations/open_clip) for models and the published zero-shot table, and [clip_benchmark](https://github.com/LAION-AI/CLIP_benchmark) for dataset classnames and prompt templates.
