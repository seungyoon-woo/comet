# COMET

Official code for **COMET: Decoupled Distillation, Routing, and Capacity Control for Task-Agnostic Continual Vision–Language Learning** (NeurIPS 2026).

COMET (COllaborative Mixture-of-Expert Transfer) learns a stream of tasks without replay, without task identity at test time, and without retraining a shared backbone. It builds a pool of compact CLIP experts and gives each role to a separate component:

| Component | Role | Code |
|---|---|---|
| Frozen CLIP ViT-B/16 teacher | Feature reference on a shared image–text pool | `src/comet/core/teacher.py` |
| TinyCLIP experts | One full compact expert per task | `src/comet/core/student.py`, `src/comet/core/moe.py` |
| Tri-Affinity Distillation (TAD) | Keeps image–image, text–text and image–text geometry | `src/comet/core/knowledge_distillation.py` |
| Student-Aware Cross-Expert Distillation (SACED) | Aligns a new expert with compatible prior experts | `src/comet/core/knowledge_distillation.py` |
| Contextual bandit (CMAB) | Keeps or merges the new expert after training | `src/comet/core/contextual_bandit.py`, `src/comet/training/trainer.py` |
| Reconstruction router | Selects the top-k experts at test time | `src/comet/core/moe.py` |

## Installation

```bash
conda create -n comet python=3.10 -y
conda activate comet
pip install -r requirements.txt
```

The teacher (`ViT-B-16`, OpenAI weights, through `open_clip`) and the student (`wkcn/TinyCLIP-ViT-39M-16-Text-19M-YFCC15M`, through Hugging Face) are downloaded on first use.

## Data

Put all datasets under `./data` (or change `dataset.root_dir` in the config).

```
data/
├── fgvc-aircraft-2013b/   # Aircraft
├── caltech-101/           # Caltech101
├── dtd/                   # DTD
├── eurosat/               # EuroSAT
├── flowers-102/           # Flowers102
├── food-101/              # Food101
├── MNIST/                 # downloaded by torchvision on first use
├── oxford-iiit-pet/       # OxfordPet
├── stanford_cars/         # StanfordCars
├── SUN397/                # SUN397
├── covid-19/              # COVID-19 Radiography (heterogeneous sequence)
├── kather_texture/        # Kather texture 2016 (heterogeneous sequence)
├── nct-100k/              # NCT-CRC-HE-100K (heterogeneous sequence)
├── sem/                   # SEM (heterogeneous sequence)
├── cc_data/val/           # Conceptual Captions validation images (reference pool)
└── cc_output.csv          # tab-separated file with the columns: title, filepath
```

If a dataset folder contains a CoOp-style `split_zhou_*.json` file, the loader uses that split.
The reference pool (images and captions) is read from `knowledge_distillation.reference` in the config.

## Training and evaluation

Every run trains the task sequence in order, evaluates on all tasks after each task, and prints the Transfer / Average / Last summary at the end.

```bash
# Quick installation check (two tasks, a few iterations)
python main.py configs/smoke.yaml --experiment_dir smoke

# X-TAIL, 10 tasks, full-shot
python main.py --seed 42 --experiment_dir xtail_full

# X-TAIL, 16-shot
python main.py --few_shot 16 --few_shot_seed 42 --seed 42 --experiment_dir xtail_16shot

# Heterogeneous 4-task sequence
python main.py configs/hetero4.yaml --seed 42 --experiment_dir hetero4
```

All settings are in `configs/base_config.yaml`. A YAML file passed as the first argument is merged on top of it.
Running the same command again with the same `--experiment_dir` resumes from the latest task checkpoint.

### Ablations

```bash
python main.py configs/ablation/no_tad.yaml            # TAD off
python main.py configs/ablation/no_saced.yaml          # SACED off
python main.py configs/ablation/no_tad_no_saced.yaml   # both off
python main.py configs/ablation/always_expand.yaml     # merge policy: never merge
python main.py configs/ablation/always_merge.yaml      # merge policy: always merge
python main.py configs/ablation/random_merge.yaml      # merge policy: random
```

### Outputs

Each run writes to `experiments/<name>/`:

- `task_<k>.pt`: checkpoint after task `k` (experts, routers, bandit state, evaluation matrix)
- `evaluation_results.json`: accuracy matrix and continual-learning metrics
- `performance_matrix.png`: accuracy matrix plot
- `merge_bandit_events.jsonl`: keep-or-merge decisions of the capacity controller

## Repository layout

```
main.py                  # entry point
configs/                 # base config, heterogeneous sequence, ablations
src/comet/core/          # teacher, experts, router, distillation losses, bandit
src/comet/training/      # per-task training loop, merging, checkpoints
src/comet/evaluation/    # accuracy matrix and Transfer / Average / Last
src/data/                # dataset loaders and the reference pool
```

## Citation

```bibtex
@inproceedings{woo2026comet,
  title     = {COMET: Decoupled Distillation, Routing, and Capacity Control for Task-Agnostic Continual Vision--Language Learning},
  author    = {Woo, Seungyoon and Park, Keonhee and Kim, Gunhee},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## License

MIT. See `LICENSE`.
