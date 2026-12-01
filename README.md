# 02456 Retrieval Project (Group 68)

Lexical (TF-IDF, BM25) and dense (DPR) passage retrieval on FiQA and SQuAD, for 02456 Deep Learning (Fall 2026).

## Setup

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py                              # Evaluate the methods in config/experiment.yaml (validation split)
python main.py 'datasets=[fiqa]' 'ks=[10]'  # Override config values
python main.py 'splits=[test]'              # Test split, only for final models
python train_dpr.py                         # Train a DPR model (settings in config/fiqa_train.yaml)
```

`main.py` appends P@k, R@k and MRR@k for every method to `outputs/results.csv`. Settings are managed with Hydra in `config/`. Data are downloaded to `retrieval_data/` on first use; delete `retrieval_data/squad` if it was created before the SQuAD validation/test split was added.

## Structure

```
config/           Experiment, training, dataset and model settings.
jobs/             HPC job scripts and the configs of the final test runs.
main.py           Runs every method in config/experiment.yaml and writes the results table.
train_dpr.py      Trains the DPR query and passage encoders.
src/
├── data_utils/   Dataset loading, corpus, tokenization and the DPR batch sampler.
├── retrievers/   Retriever base class, TF-IDF, BM25, DPR and the encoders.
├── training/     DPR loss and trainer.
├── evaluation/   Metrics (P@k, R@k, MRR@k) and the validation function.
└── visualization/ Attention-map plots.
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
