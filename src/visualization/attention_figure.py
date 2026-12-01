"""Attention-map figure for the report: one FiQA test question through three encoders.

Run from the repo root:
    python -m src.visualization.attention_figure

Needs checkpoints/scratch_mean_seed0.pt and checkpoints/bert_mean_seed0.pt (FiQA runs).
Writes outputs/figures/fig_attention.pdf and .png.
"""
import os
import torch
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from transformers import AutoTokenizer
from src.retrievers.dpr import build_encoder
from src.visualization.attention_plots import draw_attention

QUESTION = 'What will my taxes be as self employed?'  # from the FiQA test split

# (title, model key, layer, head), layers and heads 0-indexed
PANELS = [
    ('(a) Scratch, untrained\nL5 H2', 'scratch_untrained', 4, 1),
    ('(b) Scratch, trained\nL5 H2', 'scratch_trained', 4, 1),
    ('(c) BERT, trained\nL4 H6 (previous token)', 'bert_trained', 3, 5),
    ('(d) BERT, trained\nL3 H10 (next token)', 'bert_trained', 2, 9),
]


def load(cfg_name, ckpt=None):
    """Build an encoder from config/model/<cfg_name>.yaml and load the query encoder of a checkpoint."""
    cfg = OmegaConf.load(f'config/model/{cfg_name}.yaml')
    cfg.pooling_type = 'mean'  # pooling does not change the attention maps
    torch.manual_seed(0)  # the untrained scratch model gets the same start as the seed-0 run
    enc = build_encoder(cfg)
    if ckpt is not None:
        enc.load_state_dict(torch.load(ckpt, map_location='cpu')['query_encoder'])
    return enc.eval()


def main(out_dir='outputs/figures'):
    tok = AutoTokenizer.from_pretrained('bert-base-uncased')
    batch = tok([QUESTION], return_tensors='pt')
    ids, mask = batch['input_ids'], batch['attention_mask']
    tokens = tok.convert_ids_to_tokens(ids[0])

    encoders = {
        'scratch_untrained': load('encoder'),
        'scratch_trained': load('encoder', 'checkpoints/scratch_mean_seed0.pt'),
        'bert_trained': load('bert', 'checkpoints/bert_mean_seed0.pt'),
    }
    maps = {}
    with torch.no_grad():
        for name, enc in encoders.items():
            _, maps[name] = enc(ids, mask, return_attention=True)

    fig, axes = plt.subplots(1, len(PANELS), figsize=(3.0 * len(PANELS), 3.6), layout='constrained')
    for i, (ax, (title, key, layer, head)) in enumerate(zip(axes, PANELS)):
        im = draw_attention(ax, maps[key][layer][0, head], tokens, title=title, cmap='Blues',
                            fontsize=8, show_yticklabels=(i == 0))
        ax.title.set_fontsize(9)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_color('#bbbbbb')
    axes[0].set_ylabel('query token (looking)', fontsize=9)
    fig.supxlabel('key token (looked at)', fontsize=9)
    cbar = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.01)
    cbar.set_label('attention weight', fontsize=9)
    cbar.outline.set_visible(False)

    os.makedirs(out_dir, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{out_dir}/fig_attention.{ext}', dpi=200, bbox_inches='tight')
    print('saved', f'{out_dir}/fig_attention.pdf')


if __name__ == '__main__':
    main()
