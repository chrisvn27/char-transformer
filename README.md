# char-transformer

A character-level, decoder-only Transformer (GPT-style) built from scratch in PyTorch and trained on Tiny Shakespeare. The goal was to understand each component by building it myself, then measure what each piece actually contributes.

**Best result:** validation loss **1.4775** (perplexity about 4.4 over a 65-character vocabulary), from a 256-dim, 4-layer model with about 3.2M parameters.

![Train and validation loss](loss_curves.png)

*Reference run: n_embd=256, 4 layers, 4 heads, dropout 0.2, lr 0.002, window 128, batch 64, AdamW. Best validation loss 1.4775 at step 5700 (train 1.17 there); early stopping ended the run at step 6700. The dashed line marks the saved checkpoint. The y-axis starts at 1.0 and stops at 2.6, which hides the first ~100 steps.*

## Sample output

Prompt: `To be, or not to be, that is the question:`

```
To be, or not to be, that is the question:
Begin the fancy of gentle reasons a good repost,
And to ship you go venge, and I past at all.

GREMIO:
Come on, get you
```

The model has learned the layout of a play (speaker names, line breaks, verse-like lines) and many real words. The text is not coherent, which is what a 3M-parameter character model trained on about 1.1M characters should be expected to produce.

## What is implemented

- Token embedding and learned position embedding
- Causal multi-head self-attention, written as a `Head` module (separate Q, K, V projections, scaled dot-product scores, lower-triangular mask, softmax) plus a `Multihead` module (concatenate the heads, then an output projection)
- Position-wise feed-forward network (n_embd, then 4 x n_embd with ReLU, then back to n_embd)
- Pre-LayerNorm residual blocks, stacked, with a final LayerNorm and a linear output head
- Dropout in the attention weights, the attention output, and the feed-forward output
- Training with AdamW, evaluation every 100 steps (mean of 100 random batches), GPU support, saving the best-validation checkpoint, and early stopping
- A bigram language model as the baseline

## Results

Data: Tiny Shakespeare (about 1.1M characters, 65 distinct characters), split 90/10 into contiguous train and validation parts. Training samples random windows of 128 characters, batch size 64.

The first rows use n_embd=32, lr 0.01, 5000 steps. Values are the losses at about step 4900 unless the row says "best checkpoint".

| run | train | val |
|---|---|---|
| Bigram baseline | 2.45 | 2.48 |
| 1 attention head, no FFN | 2.29 | 2.34 |
| 4 heads + output projection | 2.00 | 2.14 |
| + feed-forward network | 1.77 | 1.94 |
| 1 block (residual + LayerNorm) | 1.71 | 1.88 |
| 3 blocks (about 46k parameters) | 1.56 | 1.77 |
| 3 blocks, dropout 0.1 | 1.65 | 1.81 |
| n_embd 128, 3 layers, no dropout | 1.23 | 1.59 |
| n_embd 128, dropout 0.1 | 1.32 | 1.55 |
| n_embd 128, dropout 0.2 | 1.40 | 1.61 |
| n_embd 128, dropout 0.1, lr 0.005 | 1.28 | 1.53 |
| + 4 layers (about 825k parameters) | 1.25 | about 1.51 |
| n_embd 256, 4 layers, dropout 0.1, lr 0.002, best checkpoint | about 1.16 | 1.490 |
| n_embd 256, 4 layers, dropout 0.2, lr 0.002, best checkpoint (reference run, about 3.2M parameters) | about 1.17 | **1.4775** |

Heads sweep at fixed width (n_embd 128, 4 layers, dropout 0.1, lr 0.005; the number of heads does not change the parameter count, because the Q, K, V projections have the same total size):

| heads | train | val | best step |
|---|---|---|---|
| 1 | 1.30 | 1.528 | 4300 |
| 2 | 1.27 | 1.502 | 4900 |
| 4 | 1.23 | 1.492 | 5400 |
| 8 | 1.19 | 1.481 | 7200 (reached the 8000-step limit while still improving slowly) |

All values are at the best-validation checkpoint. The 8-head run trained longer than the others before stopping, so compare the heads at an equal step (see Findings) before reading its numbers as better.

Validation loss fluctuates by about ±0.01 between evaluations on a plateau (standard deviation about 0.007 over the later stretch of three runs), and runs with different seeds will differ by more, so differences below about 0.02 should be treated as ties.

## Findings

- **What each piece added.** Each architectural step lowered validation loss: bigram to one attention head (-0.14), to multiple heads (-0.20), adding the feed-forward network (-0.20), residual connections and LayerNorm (-0.06), and stacking three blocks (-0.11). Attention only decides where information comes from, so the feed-forward layer is what adds computation within a position. Residuals and LayerNorm add little by themselves, but they are what make deeper stacks trainable. The step from one head to four also doubled the parameters, so it does not isolate the effect of heads (hence the sweep above).
- **Width helped most, with diminishing returns.** Going from 32 to 128 dimensions moved validation loss from 1.77 to about 1.55. Going from 128 to 256 only improved it by about 0.02-0.03 while training loss kept falling. An extra layer at 128 dimensions gave about 0.02.
- **Heads: a gain from 1 to 2, then a plateau.** At fixed width and parameter count, more heads lowered training loss steadily (at step 4900: 1.29, 1.27, 1.24, 1.23 for 1, 2, 4, and 8 heads). Validation improved from 1 to 2 heads (1.529 to 1.502) and then tied (1.501 for 4 heads, 1.508 for 8). More heads let the model fit the training data better, but beyond 2 they did not generalize better at this size.
- **Dropout depends on model size.** At 32 dimensions dropout hurt (1.77 to 1.81): the model was capacity-limited, and regularizing it removed what it could learn. At 128 dimensions, 0.1 helped (1.59 to 1.55) while 0.2 was too much (1.61). At 256 dimensions, 0.1 and 0.2 tied within noise (1.490 against 1.4775).
- **The learning rate has to shrink as the model grows.** At 256 dimensions, lr 0.005 made the loss plateau around 2.5, close to the bigram baseline, which suggests the attention layers were contributing little. Lowering the lr to 0.002 fixed it (loss 1.56 at step 500). Across these runs the best lr fell by roughly the same order as the width grew, but this is a rough heuristic, not a rule.
- **Early stopping selects a checkpoint; it does not prevent overfitting.** In a longer run at 256 dimensions, validation loss bottomed out near 1.49 around steps 3800-4800 and then rose to about 1.53 by step 7900 while training loss fell to 1.01. Saving the best-validation checkpoint and stopping after 10 evaluations without improvement keeps the good model and saves time.
- **The ceiling looks data-limited.** Validation loss settled around 1.48-1.50 while training loss kept dropping as the model grew, which suggests that about 1.1M characters of text is the limit for this approach.

## Limitations

- Each configuration was run once, with one seed (42), and the effect of the seed was not measured. Differences below about 0.02 in validation loss should be treated as ties.
- The reported best validation loss is the minimum of noisy estimates, so it is slightly optimistic. There is no separate test set.
- Results may differ slightly across hardware and PyTorch versions.

## How to run

```
pip install -r requirements.txt
python src/get_data.py   # downloads Tiny Shakespeare into data/
python src/train.py      # trains with early stopping; saves the best weights and a results JSON
python src/plot.py       # redraws loss_curves.png from the saved reference run
```

To plot a different run, change `results_file` at the top of `src/plot.py`.

Training uses a GPU if one is available. The weights (`.pth` files) are not committed; running `train.py` reproduces them. The settings (width, layers, heads, dropout, lr) are set at the top of the `__main__` block in `src/train.py`. The text is loaded in `src/data.py`.

## Repository layout

- `src/get_data.py` - downloads the Tiny Shakespeare text into `data/`
- `src/data.py` - loads the text, the character encoder/decoder, and batch sampling
- `src/model.py` - `Head`, `Multihead`, `FeedForward`, `Block`, `Transformer`, and the bigram baseline
- `src/train.py` - training loop, evaluation, early stopping, saves the results JSON
- `src/plot.py` - draws the loss curves from a results JSON
- `requirements.txt` - Python dependencies
- `loss_curves.png` - figure for the reference run
- `transformer_n256_h4_L4_p0.2_lr0.002.json` - results of the reference run
- `transformer_n128_h*_L4_p0.1_lr0.005.json` - results of the heads sweep