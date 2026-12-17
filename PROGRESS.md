# Progress

Source of truth for scope and done criteria: the phase plan doc. This file only tracks status.

## Phase 0: Setup (done 2026-11-14)

- [x] Repo structure, configs, seeds, JSON results
- [x] `data.py` (clip_benchmark loaders, Liao et al. splits)
- [x] `evaluate.py` (accuracy, loss, margin, comparison with published OpenCLIP table)
- [x] `finetune.py` (last 6 visual blocks, frozen text anchors, before/after evaluation)
- [x] CPU sanity tests and smoke test pass (20 tests, random weights, fake data)
- [x] Pretrained weights: OpenAI with QuickGELU (Liao et al. App. A)
- [x] Liao et al. and SAE-FT recipes noted; configs use Liao values, unstated ones marked `[ours]`
- [x] Colab: zero-shot eval of untouched ViT-B/16 roughly matches published values
- [x] Colab: one Flowers102 fine-tune runs end to end

### Results

Check 1, zero-shot of the untouched model (`results/phase0/eval_zeroshot_vitb16_20261114T004740Z.json`):

| Dataset | Ours | Published | Diff (pts) |
|---|---|---|---|
| CIFAR-10 | 0.9080 | 0.9077 | +0.03 |
| CIFAR-100 | 0.6695 | 0.6695 | 0.00 |
| DTD | 0.4479 | 0.4495 | -0.16 |
| Food101 | 0.8872 | 0.8872 | 0.00 |
| EuroSAT | 0.5430 | 0.5594 | -1.64 (own split) |
| Flowers102 | 0.7115 | 0.6907 | +2.08 (unexplained) |

Check 2, Flowers102 fine-tune, seed 0 (`results/phase0/finetune_flowers_vitb16_seed0_20261114T012159Z.json`):

| Dataset | Before | After | Change (pts) |
|---|---|---|---|
| Flowers102 (n = 2,000) | 0.6925 | 0.9710 | +27.9 |
| EuroSAT | 0.5430 | 0.4569 | -8.6 |
| Food101 | 0.8872 | 0.8766 | -1.1 |
| CIFAR-100 | 0.6695 | 0.6600 | -0.9 |
| CIFAR-10 | 0.9080 | 0.9051 | -0.3 |
| DTD | 0.4479 | 0.4489 | +0.1 |

Liao et al. Table 1 (B/16, Flowers102): 0.697 to 0.9735. Checkpoint `finetune_flowers_vitb16_seed0.pt` is in Google Drive.
Environment: Colab Tesla T4, Python 3.13, torch 2.14.1, open_clip 3.3.0.

### Carried into Phase 1
- Forgetting on CIFAR-10, CIFAR-100, Food101, DTD is 1 pt or less; EuroSAT carries most of it. Use several seeds.
- Open: harsher fine-tune as an extra setting? Flowers zero-shot +2.1 pts vs published? Keep EuroSAT for B/16? Augmentation?

## Phase 1: Pilot (done 2026-11-25)

Question: which part of the trained blocks carries the gain, and which the forgetting?
Setup, as in the plan: two targets, Flowers102 and EuroSAT, fine-tuned separately, 3 seeds each, Liao recipe, full held-out sets (for each target, the other five datasets). Groups and bias rules from Liao et al. App. A.

- [x] `src/components.py`: revert / retain VO, QK, MLP, LayerNorm; resumable per-checkpoint JSON
- [x] `src/aggregate_phase1.py`: mean ± std over seeds, Markdown table
- [x] Tests (35 pass), including a numeric check that in_proj rows are Q, K, V
- [x] `notebooks/01_phase1_colab_runner.ipynb`: results written straight to Drive, finished fine-tunes skipped, components resume, push after every step (`src/runner.py`)
- [x] Flowers102: fine-tunes seeds 0 (Phase 0), 1, 2; components for seeds 0, 1, 2; table. The seed 1 fine-tune JSON was lost before push; its numbers are in the components `ft` condition
- [x] EuroSAT: fine-tunes seeds 0, 1, 2; components for seeds 0, 1, 2; table
- [x] Compare both tables; decision rule applied
- [ ] Bar chart (optional)

### Results

Mean over 3 seeds, from `results/phase1/summary_components_flowers.json` and `summary_components_eurosat.json`. Forgetting = average zero-shot drop on the five held-out datasets, in points.

| Target | Fine-tuned acc (gain) | Forgetting | Forgetting after reverting MLP | Target acc lost by reverting MLP | VO only: gain kept / forgetting |
|---|---|---|---|---|---|
| Flowers102 | 97.1 (+27.9) | 2.1 | -0.2 | 11.4 | 46% / -0.1 |
| EuroSAT | 98.3 (+42.6) | 3.8 | -0.3 | 1.5 | 92% / -0.1 |

- The MLP updates cause almost all of the forgetting in both models.
- Reverting them costs 11.4 points of task accuracy on Flowers102 but only 1.5 on EuroSAT.
- The VO updates alone keep 46% (Flowers102) and 92% (EuroSAT) of the gain with no forgetting. QK and LayerNorm have little effect.
- Matches Liao et al. Table 1 (B/16, Flowers102): recovery VO 45.9% vs 43.8%, MLP 80.6% vs 80.8%, MLP necessity 11.4 vs 12.4.
- Caveats: one model, last 6 blocks only, two targets; for the Flowers102 model most forgetting is on EuroSAT and CIFAR-10 / DTD are within seed noise.

### Decision rule outcome
Forgetting is mostly MLP, so Phase 2 extends to MLP deltas while keeping VO. Open: whether SITH's COMP labels can be applied to MLP output directions. To confirm at the supervisor checkpoint.

## Phase 2: Decompose and score (started 2026-12-07)

Started before the supervisor checkpoint, by decision (2026-12-07). Uses the official sith code (github.com/frangente/SITH, MIT, commit ee45a34).

- [x] `src/deltas.py`: per-head VO change (sith, fold-ln + centring) and MLP output-layer change, split by SVD (sith.linalg.svd); tests check VO against a hand computation
- [x] `notebooks/02_phase2_colab_runner.ipynb`
- [x] Colab: deltas for Flowers102 and EuroSAT, seeds 0 to 2 (`results/phase2/deltas_*.json`)
- [x] Concept book: ConceptNet encoded with ViT-B/16's text encoder (sith's own scripts, unchanged; bare words, no template)
- [x] Image mean for ViT-B/16: `src/image_mean.py`, sith's method on 10,000 shuffled CC12M images (sith uses all of CC12M); decided 2026-12-08, option A
- [x] Coverage: how many directions to label (`results/phase2/coverage_20261208T102822Z.json`). Decided 2026-12-08: label 48 VO directions per head and analyse 32 (33 to 48 as robustness check); MLP all 64
- [x] `src/label.py`: COMP labels (sith defaults: comp-0.3, 5 words, ConceptNet), both signs of each direction, fit score per direction
- [x] Colab: labels for all 6 models (`results/phase2/labels_*.json`)
- [x] `src/scores.py`: sigma, relevance (contrastive), novelty, overlap with held-out class names; checks: fit, cross-seed stability. Decided 2026-12-17 (overlap added; class-name similarities as z-scores against random directions)
- [x] Colab: scores for all 6 models (`results/phase2/scores_*.json`, commit c3357d1)
- [x] Sanity check (`results/phase2/scores_sanity.json`): on its own class names the matching model beats the other model and random, all seeds, VO and MLP. **PASS** (z on own names 3.4 to 4.2 vs 0.7 to 1.2 for the other model)
- [x] Notebook: finished sections skip and show their saved output; printed output kept in `results/phase2/logs/`

**Phase 2 done (2026-12-17).** Every direction is listed with its words and scores in `results/phase2/scores_*.json`.

Findings (from `results/phase2/`):
* VO novelty 0.23 to 0.24, MLP novelty about 0.66 (random direction 0.71): attention changes mostly reuse pretrained directions, MLP changes write mostly new ones.
* Overlap with held-out class names is higher for EuroSAT (VO 1.11 to 1.14, MLP 1.28 to 1.31) than for Flowers102 (0.91 to 1.01); EuroSAT also forgot more in Phase 1. Two models only, not a test.
* Strongest EuroSAT MLP direction (last block): "permanent" (+v) vs "annual" (-v), the classes PermanentCrop and AnnualCrop. Strongest Flowers102 MLP direction: "beautiful flower".

Decisions: label 48 VO directions per head, analyse 32; MLP all 64; both signs; overlap added as a 4th score; class-name similarity as z-scores against 2,000 random directions.

Caveats:
* COMP fit about 0.35 (cosine), so 5 words explain only part of a direction.
* The MLP change is measured on its output layer only; the input-layer change (c_fc) is not captured.
* MLP novelty may be high partly because the pretrained top 64 directions cover little of that layer; not yet checked.
* No random baseline for cross-seed stability yet (values 0.68 to 0.74).
* Held-out names also get positive z (0.6 to 2.1), so overlap is meaningful only in comparison, not in absolute terms.
* CIFAR-10, CIFAR-100, DTD and Food101 class names come from openai/CLIP data/prompts.md; Flowers102 and EuroSAT names match our evaluation.

**Done when:** a results file lists every direction with its label and three scores (now four).

## Gate
Planned: Phases 2 to 6 start only after the professor checkpoint (after Phase 1). Phase 2 started 2026-12-07 before a reply; on 2026-12-17 decided to continue without waiting for one (no reply to the emails).
