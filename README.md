# GPT from scratch on Tiny Shakespeare — dropout 0.1 runs

Two decoder-only transformer (GPT) models trained on Tiny Shakespeare
(1,115,394 chars), character-level, with **dropout = 0.1**:

| tag | layers/embd/ctx | params | dropout | iters | val loss | top-1 | ppl |
|-----|-----------------|--------|---------|-------|----------|-------|-----|
| `small_d01` | 4 / 64 / 96   | 0.21M | 0.1 | 2500 | 1.9525 | 41.92% | 7.10 |
| `big_d01`   | 8 / 64 / 128  | 0.41M | 0.1 | 3000 | 1.7906 | 46.13% | 6.05 |

**Takeaway:** the bigger model wins (lower loss, higher next-token accuracy) —
more capacity pays off at a fixed dropout and iteration budget.

## Files

- `checkpoint_small_d01.pt` / `checkpoint_big_d01.pt` — best-val-loss weights (self-describing)
- `losses_small_d01.csv` / `losses_big_d01.csv` — iteration, train loss, val loss, lr
- `loss_curve_small_d01.png` / `loss_curve_big_d01.png` — per-run loss plots
- `comparison_d01.png` — the two runs overlaid
- `sample_small_d01.txt` / `sample_big_d01.txt` — generated text
- `input.txt` — the corpus
- `train_gpt.py` / `generate.py` / `evaluate.py` — run / sample / evaluate

## Use

```bash
python generate.py --checkpoint checkpoint_big_d01.pt --prompts "ROMEO:" --temperature 0.8 --top_k 40
python evaluate.py --checkpoints checkpoint_small_d01.pt checkpoint_big_d01.pt
```
