# 02456 Retrieval Project

Starter code for information retrieval project work in the 02456 Deep Learning course (Fall 2026).

## Setup

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py            # Run TF-IDF on FIQA
python main.py top_k=20   # Override a config value
```

This prints recall@k for the train, validation and test splits. Settings are managed with Hydra in `config/`.

## Structure

```
config/           Experiment, dataset, retriever, and model settings.
main.py           Runs retrieval using TF-IDF and a preliminary evaluation pipeline.
src/
├── data_utils/   Dataset loading, corpus, document and query classes.
├── retrievers/   Retriever base class, TF-IDF, BM25 and DPR.
├── training/     DPR loss and trainer.
└── evaluation/   Recall metric.
```

## Reproducing the report

All runs were done on the DTU HPC cluster (LSF, one Tesla V100 or A100 GPU). The job scripts are in `jobs/`, the configs for the final test runs in `jobs/configs/`. The scripts use paths from our HPC setup (`~/jobs`, `~/venv_dl`, checkpoints on scratch), so change these to your own. The checkpoints are not in the repository: train them first with the scripts below, then point the `checkpoint_path` entries in `jobs/configs/` to them.

Setup on the HPC:

    module load python3/3.11.9
    source ~/venv_dl/bin/activate

Training (one script per model, e.g.):

    bsub < jobs/bert_cls_seed0.sh

The pooling and dropout ablations, the scratch mean seeds of Table 1 and the second BERT mean run ran on the A100 queue (`gpua100`; the V100 queue does not work with the current torch release). From the repo root:

    bash jobs/scratch_ablation_runs.sh

`jobs/submit_a100.sh` explains the setup for these runs.

Final test runs (one per dataset and model type):

    python main.py --config-dir jobs/configs --config-name freeze_fiqa
    python main.py --config-dir jobs/configs --config-name freeze_squad
    python main.py --config-dir jobs/configs --config-name freeze_fiqa_scratch
    python main.py --config-dir jobs/configs --config-name freeze_squad_scratch

The data are downloaded on first use.

Attention maps (Appendix E), on a laptop with `checkpoints/scratch_mean_seed0.pt` and `checkpoints/bert_mean_seed0.pt`:

    python -m src.visualization.attention_figure
