<div align="center">

# Manifold Pretraining Engineering

**Right Geometry, Right Time, Right Place**

Yihuai Hong · Hanxi Ma · Chen Zhao

[![arXiv](https://img.shields.io/badge/arXiv-2611.38504-b31b1b)](https://arxiv.org/abs/2611.38504) [![Project page](https://img.shields.io/badge/Project-page-1f6feb)](https://yihuaihong.github.io/manifolds/) [![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-Hugging%20Face-ffcc4d)](https://huggingface.co/YihuaiHong/manifold-pretraining-engineering) [![License: MIT](https://img.shields.io/badge/License-MIT-2ea44f)](LICENSE)

A **manifold prior** is an auxiliary pretraining loss that pulls a model's representations of a concept towards the manifold interpretability finds for it, such as a helix for numbers.

<img src="https://yihuaihong.github.io/manifolds/media/readme_pretraining.gif" width="640" alt="A 53M model pretrained from scratch: number representations without and with the helix prior, and accuracy on unseen addition problems over training for the helix prior, no prior and a shuffled helix">

<sub>A 53M model pretrained from scratch with 2% arithmetic: its numbers without and with the helix prior (top), and its accuracy on unseen sums (bottom; one seed).</sub>

</div>

## Quick Links

- [Results](#results)
- [The prior](#the-prior)
- [Quick start](#quick-start)
- [Reproduce with Claude Code](#reproduce-with-claude-code)
- [Reproducing the paper](#reproducing-the-paper)
- [Repository](#repository)
- [Citation](#citation)

## Results

- **18% → 70%**: held-out addition accuracy of a 53M model pretrained from scratch on scarce arithmetic data (2% of tokens).
- **Every size up to 1.07B**: with the data fixed (300M tokens, 7% arithmetic), the gain is 22.8 to 36.1 points at nine sizes from 53M to 1.07B and grows with model size (53% → 89% at 1.07B).
- **Six priors at once**: numbers, dimensions, cities, countries, a torus and a grid all improve without detected interference, and reach the final accuracy of the best model without priors after only 8–30% of training; at 1.07B, +49.9 points on numbers and +45.0 on dimensions, in every seed.
- **99% vs. ≤ 11%**: three-digit numbers (700–999) seen only in web text are added correctly at most about 11% of the time without a prior, in every configuration we tested; with a helix prior on their embeddings kept on to the end, 99%.
- **≈ 5× sooner**: fine-tuning an OLMo-2-7B checkpoint still learning addition, the prior reaches 90% held-out accuracy about five times sooner and ends at 100%, against about 95% without it.
- **Even in plain web text**: a prior applied only to numbers in ordinary web text, never to the problems, adds 43.5 points at 190M (2% arithmetic).

<sub>Accuracy on held-out problems, averaged over training unless stated; means over 8 seeds; models without priors at their best learning rate. Settings and qualifiers are in the paper.</sub>

The prior helps most with the **right geometry** (a shuffled helix hurts), at the **right time** (while the task is being learned) and in the **right place** (the concept's own tokens, even in web text).

<p align="center"><img src="https://yihuaihong.github.io/manifolds/media/readme_finetune.gif" width="600" alt="Fine-tuning OLMo-2-7B on addition: held-out accuracy over fine-tuning steps with the helix prior, without a prior and with a shuffled helix"><br><sub>OLMo-2-7B at its 9B-token checkpoint, fine-tuned on addition: 50% held-out accuracy after 900 steps with the helix prior, 4,150 without.</sub></p>

## The prior

```math
\mathcal{L} \;=\; \mathcal{L}_{\mathrm{LM}} \;+\; \lambda_t\,\bigl(1-\mathrm{CKA}(H,F)\bigr)
```

**H**: hidden states of the concept's tokens in a batch, at two layers (a third and two thirds of the depth). **F**: their target coordinates. CKA is linear CKA; λ is on from 5% to 40% of training in most runs. In your own PyTorch training loop:

```python
import math, torch

def helix(x, periods=(2, 5, 10, 100, 1000)):
    """Helix coordinates of integers x: cos and sin of 2*pi*x/T for each period T, plus x/1000."""
    x = x.double()
    cols = [f(2 * math.pi * x / T) for T in periods for f in (torch.cos, torch.sin) if (T, f) != (2, torch.sin)]
    return torch.stack(cols + [x / 1000], dim=-1)

def manifold_prior(H, F):
    """1 - linear CKA between states H [n, d] and target coordinates F [n, k] of the same n tokens."""
    F = F[:, F.std(0) > 1e-9]                      # drop coordinates that are constant in this batch
    F = ((F - F.mean(0)) / F.std(0)).float()
    H = H.float() - H.float().mean(0)
    G, K = H @ H.T, F @ F.T
    return 1 - (G * K).sum() / (G.norm() * K.norm() + 1e-8)

# In the training step: rows, cols index the number tokens in the batch, values are the numbers they stand for.
out = model(input_ids, labels=input_ids, output_hidden_states=True)
F = helix(values)
prior = sum(manifold_prior(out.hidden_states[L][rows, cols], F) for L in layers) / len(layers)
loss = out.loss + lam * prior                      # lam = 5 inside the window (5% to 40% of steps), 0 outside
```

Here `layers = [n_layers // 3, 2 * n_layers // 3]`. For another concept, swap `helix` for its target: circles for cycles, spheres for places, lattices for integer vectors. The repository's version: `cka` and `centred_gram` in `tools/pretrain_helix.py`, targets in `features` of `tools/pretrain_range.py`.

## Quick start

Python 3.11 with the versions the runs used (torch 2.10.0 for CUDA 12.8, transformers 4.57.6):

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r results/331-env311/requirements311.txt
```

**Check a paper number without a GPU.** `python tools/pt2main_summary.py` reads `results/` and prints the curve averages of Figure 1d over 8 seeds: 18.4 without the prior, 69.9 with it.

**Pretrain** a 53M model with and without the helix prior (300M tokens, 2% arithmetic; under an hour each on one A100):

```bash
# FineWeb-Edu sample-10BT, OLMo-2 tokenizer, at the dataset commit the runs used
python tools/pretrain_data.py --tokenizer allenai/OLMo-2-1124-7B --out data/pretrain_data \
  --tokens 400000000 --revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9

# helix prior on the operands, from 5% to 40% of training
python tools/pretrain_range.py --data data/pretrain_data --tokenizer allenai/OLMo-2-1124-7B \
  --tokenization whole --out out/helix --arith_lines 1 --lr 2e-3 --seed 0 \
  --target helix3 --schedule window --window 0.05,0.4 --site ctx

# no prior, at its own best learning rate
python tools/pretrain_range.py --data data/pretrain_data --tokenizer allenai/OLMo-2-1124-7B \
  --tokenization whole --out out/none --arith_lines 1 --lr 8e-3 --seed 0 --target none
```

<details>
<summary><b>Outputs, other settings and fine-tuning OLMo-2-7B</b></summary>

Each run writes `run_whole_<target>_seed<s>.json`: held-out accuracy per operand-length bucket (`held_b11` … `held_b33`) at every evaluation.

| To change | Flag |
|---|---|
| prior on numbers in web text | `--site text` |
| 7% arithmetic | `--arith_lines 4` |
| model size | `--d_model`, `--n_layers`, `--n_heads`, `--d_ff` |
| training tokens | `--tokens` |

Fine-tune OLMo-2-7B with the prior (two-digit addition, 1,500 training pairs, LoRA, prior at layers 4, 8, 12, 16):

```bash
python tools/fetch_olmo.py --revision stage1-step2000-tokens9B --dest models/OLMo-2-7B-9B
python tools/manifold_train.py --model models/OLMo-2-7B-9B --out out/ft --mode lora --lam 20 \
  --geoms none,helix,helix_shuf --seeds 0
```

Each run writes `run_<geometry>_seed<s>.json`; other tasks, targets and splits are in the script header.

</details>

## Reproduce with Claude Code

In a clone of this repository, start [Claude Code](https://claude.com/claude-code) and type `/reproduce`. The command's prompt is [`.claude/commands/reproduce.md`](.claude/commands/reproduce.md); any other coding agent can be given the same file as its instructions.

| Command | What it does | Needs |
|---|---|---|
| `/reproduce check` | reads the stored per-seed results and checks the 18.4 → 69.9 of Figure 1d | no GPU |
| `/reproduce pretrain` | reruns the 53M comparison of Figure 1d (helix prior against no prior, each at its own best learning rate) | one GPU, about an hour per run |
| `/reproduce finetune` | reruns the OLMo-2-7B fine-tuning of Figure 1h | one GPU that fits OLMo-2-7B with LoRA |

The agent writes the commands it ran and its numbers, next to the paper's, to `REPRODUCTION.md`.

## Reproducing the paper

Every figure and table maps to a trainer, the job scripts that ran it and its stored outputs (JSON and CSV, no weights).

<details>
<summary><b>Figure and table → code → runs</b></summary>

Scripts are in `tools/` unless a path is given; `make_jobs_*.py` are in `torch/llmadd_torch/`, and `runs/` is `torch/llmadd_torch/runs/`.

| Paper | Code | Runs |
|---|---|---|
| **Fig. 1a–d** · pretraining, 53M | `pretrain_range.py`; tasks from `make_pt2main_tasks.py` (e.g. `tasks/350-pt2b-lr2e-3-win-ctx-s0.sh`); read-out `pt2main_summary.py`; panels b, c: `--save_at` and `fig1_export.py` (branch `fig1-export`) | `results/*-pt2b-*/`, `runs/fig1_pt2b/` |
| **Fig. 1e–h** · fine-tuning OLMo-2-7B | `manifold_train.py --train_pairs 7000 --epochs 10 --fixed_test --curve_every 50`; `make_jobs_broad.py`, `make_jobs_s1.py`, `make_jobs_viz.py`; 3-D axes as in `viz_helix3d.py` | `results/b3-curve-9B-n7000-*-torch/`, `results/s1-curve-9B-n7000-*-torch/`, `runs/viz-9B-n7000-*/` |
| **Fig. 2** · gain vs. size at fixed data | `make_jobs_pttpp.py` (read-out `pttpp_summary.py`, branch `ladder-tpp`), `make_jobs_pt2same.py`, `make_jobs_pt300x.py`, `make_jobs_ptsz.py` (read-out `runs/ptsz/readout_ptsz.py`), `make_jobs_pt2sz.py` (read-out `runs/pt2sz/readout_pt2sz.py`) | `runs/pttpp/`, `runs/pt2same/`, `runs/pt300x/`, `runs/ptsz/`, `runs/pt2sz/` |
| **Fig. 3** · right time and place | `make_jobs_pt999.py`, `make_jobs_pt999b.py`; read-out `pt999_summary.py` | `runs/pt999/`, `runs/pt999b/` |
| **Fig. 4** · the benefit window, OLMo-2 1B–32B | `manifold_train.py`, `concept_train.py`, `fetch_olmo.py` (e.g. `tasks/081-curve-lora-lam20-s1-2000.sh`) | `results/` of the OLMo-2 fine-tuning tasks at each checkpoint and size |
| **Fig. 5** · the window for Pythia | `pythia_train.py` (e.g. `tasks/242-pythia-160m-step1000.sh`) | `results/*-pythia-*/` |
| **Fig. 6a (App. G)** · model size, 2% | as Fig. 1a–d (e.g. `tasks/358-pt2s190-lr6e-4-win-ctx-s0.sh`); 505M: `make_jobs_pt2s505.py` | `results/*-pt2s190-*/`, `runs/pt2s505/` |
| **Fig. 6b (App. G)** · model size, 7% | `make_jobs_ptlr.py`, `make_jobs_ptlr1b.py`; read-out `ptscale_summary.py` (1.07B: branch `ladder-1b`); 93M: `make_jobs_pt300x.py`; 136M, 294M, 391M, 731M: `make_jobs_ptsz.py`, read-out `runs/ptsz/readout_ptsz.py` | `runs/ptlr/`, `runs/ptlr_1b/`, `runs/pt300x/`, `runs/ptsz/` |
| **Table 1** · six priors together | [below](#six-priors-together-table-1) | `runs/pt6v2/` |
| **Sec. 4.4, App. J** · six priors at 190M–1.07B | the Table 1 recipe at three sizes: `runs/pt6v2_size/make_pt6sz_jobs.py` (seed 16), `make_pt6sz_rep.py` (more seeds and learning rates), `make_pt6sz_1b_fix.py` (1.07B); read-out `runs/pt6v2_size/sizeread.py` | `runs/pt6v2_size/` |
| **Table 2** · parts of the helix; three operations | `manifold_train.py` (e.g. `tasks/288-p4-sep-7b-tokens42B.sh`); b: `--task mixed`, `make_jobs_mixops.py` | `results/28[89]-*/`, `results/290-*/`, `results/mo-*-torch/` |
| **Table 4 (App. B)** · concepts helped | rows from Fig. 1 and Table 1; months, weekdays: `ft36.py`, `make_jobs_ft36.py`, read-out `ft36_summary.py`; vector sums: `toy_struct.py`, `make_jobs_newmani.py` | `results/ft36-torch/`, `runs/newmani/` |
| **Table 15 (App. I)** · costs | zero-shot benchmarks: `downstream_eval.py`, `downstream_readout.py` (branch `downstream`); the other rows reuse the runs above | `runs/downstream/` |

`results/<task>/` holds run outputs. `runs/<batch>/` holds the records of the runs on our second cluster (pre-registration `AUDIT.md`, read-out scripts) and their per-seed outputs under `out*/`.

</details>

### Concept-domain data

Numbers, the calendar domains and the six priors of Table 1 need no data files; five other domains download from their original sources with one script.

<details>
<summary><b>Downloading the third-party domain data</b></summary>

The five domains of the atlas and the 36-domain screen that read third-party files (stars, emotions, landmarks, US cities, people) are not re-hosted here. `tools/atlas_fetch_data.py` downloads them into `data/atlas/` (or `$MANIFOLD_DATA`) and checks each against the copy the paper used:

```bash
pip install skyfield==1.55      # IAU star names
python tools/atlas_fetch_data.py
```

| File | Source |
|---|---|
| `gurnee_us_place.csv`, `gurnee_historical_figure.csv` | Gurnee & Tegmark (2024), [wesg52/world-models](https://github.com/wesg52/world-models) (MIT) |
| `warriner.csv` | Warriner, Kuperman & Brysbaert (2013), supplementary material of *Behavior Research Methods* 45 |
| `stars.csv` | Hipparcos main catalogue (CDS I/239) with the IAU star names in `skyfield` |
| `landmarks.csv` | coordinates of 76 English Wikipedia articles |

If the CDS server cannot be reached, download `hip_main.dat` from CDS catalogue I/239 by hand and pass `--hip hip_main.dat`.

</details>

### Six priors together (Table 1)

Six priors (λ 1 each) at learning rate 1e-3, seeds 16–23; a run takes 0.3–0.75 GPU-hours on one A100 or B200.

<details>
<summary><b>Commands and variants</b></summary>

On branch `ptdom3`. In the flags, `dim` is dimensions and `box5` is the grid.

```bash
git checkout ptdom3
python tools/pretrain_data.py --tokenizer allenai/OLMo-2-1124-7B --out pretrain_data --tokens 400000000 \
  --revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9
cd tools
python pretrain_range.py --data ../pretrain_data --tokenizer allenai/OLMo-2-1124-7B --tokenization whole \
  --out ../out/all6-lr1e-3-s16 --target helix3 --schedule window --window 0.05,0.4 --site ctx --lam_rule each \
  --prior_domains numbers,dim,cities,countries,torus,box5 --lam 1 \
  --arith_lines 1 --domains numbers,dim,cities,countries,torus,box5 --extra_lines 2 \
  --lr 1e-3 --seed 16 --tag _all6-lr1e-3 --ckpt_every 500
```

| Variant | Change |
|---|---|
| priors on until the end | `--window 0.05,1.0` |
| no prior | `--target none`, without `--schedule --window --site --lam_rule --prior_domains --lam`; learning rates 2e-3 to 6.4e-2, doubling |
| one prior alone (Six − one column) | `--lr 2e-3 --prior_domains <one>`, with `--target helix3` for numbers and `--target none` otherwise |

Cities and countries come from `geonamescache` (pip); the other domains in `tools/manifold_domains.py` read CSV files from `$MANIFOLD_DATA` (default `data/atlas`) and are skipped when those files are absent ([Concept-domain data](#concept-domain-data)). Every Table 1 run used the commit tagged `pt6v2-run`; `ptdom3` adds only this data-folder change. Pre-registration and amendments: `runs/pt6v2/AUDIT.md`.

</details>

## Repository

<details>
<summary><b>Layout</b></summary>

```
tools/                 trainers, data and read-outs
  pretrain_range.py      pretraining from scratch, 53M–1.07B, with or without priors (data: pretrain_data.py)
  manifold_train.py      LoRA fine-tuning of OLMo-2 on addition, subtraction and mixed operations
  concept_train.py       the same for weekdays, months, letters, number words and Roman numerals
  pythia_train.py        the same for Pythia; ft36.py, the 36-domain screen
  fetch_olmo.py          downloads an intermediate OLMo-2 checkpoint
  *_summary.py           read-outs, with shared definitions in readout_rules.py
tasks/                 one script per run, holding its exact trainer command
results/<task>/        run outputs
burst/                 the job runner that ran each script in tasks/ and stored its outputs in results/
torch/llmadd_torch/    job generators, records and per-seed outputs of the runs on our second cluster
```

Some trainer versions live on branches: `ptdom3` (Table 1), `fig1-export` (Figure 1 states), `scale-ladder`, `ladder-1b`, `ladder-tpp` (model size) and `downstream` (zero-shot benchmarks). `torch/llmadd_torch/` is a snapshot: its generators hard-code the paths of the cluster they ran on, so they record what was run but do not run as they are; to rerun a cell, use its trainer command. Its read-outs also hard-code the cluster root, and they read the outputs in `runs/<batch>/out*/` once that root points at `torch/llmadd_torch/`.

</details>

## Citation

```bibtex
@article{hong2026manifold,
  title   = {Manifold Pretraining Engineering: Right Geometry, Right Time, Right Place},
  author  = {Hong, Yihuai and Ma, Hanxi and Zhao, Chen},
  journal = {arXiv preprint arXiv:2611.38504},
  year    = {2026}
}
```

## License

MIT, see [`LICENSE`](LICENSE).
