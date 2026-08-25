# LLM from Scratch

LLM from Scratch is a decoder-only transformer (GPT) implemented entirely from scratch in
pure PyTorch and trained on the Tiny Shakespeare corpus. It uses character-level
tokenization and no pretrained weights — the tokenizer, model architecture, optimizer,
learning-rate schedule, and training loop all fit in a single ~350-line file.

> **100% from scratch, CPU-friendly.** No pretrained weights, no transformer libraries,
> no GPU required — both checkpoints in this repo were trained on CPU with plain
> `pip install torch`.

## Features

- **From-Scratch GPT:** Tokenizer, architecture, optimizer, and training loop are all
  implemented in [`train_gpt.py`](train_gpt.py) — no `nn.Transformer`, no third-party GPT code.
- **Modern Recipe, Minimal Code:** Pre-norm blocks, GELU MLPs, tied input/output embeddings,
  AdamW with decoupled weight decay, linear warmup + cosine decay, and gradient clipping.
- **Self-Describing Checkpoints:** Each `checkpoint_<tag>.pt` stores the weights *plus* the
  exact config and vocabulary, so `generate.py` and `evaluate.py` need no manual setup.
- **Full-Set Evaluation:** Top-1 / top-3 / top-5 next-token accuracy and perplexity computed
  over the entire validation set, not a random sample.
- **Reproducible Runs:** Fixed seed, per-run loss logs (`losses_<tag>.csv`), automatic
  loss-curve plots, and a script to overlay multiple runs.
- **Data-Agnostic:** Pass any text file via `--data` — tokenization and vocabulary size are
  inferred automatically.

## Results

Two runs at the same **dropout = 0.1**, differing only in model size and iteration budget
(Tiny Shakespeare: 1,115,394 characters, 65-character vocabulary, 90/10 train/val split):

| run | layers / embd / ctx | params | dropout | iters | val loss | top-1 acc | perplexity |
|---|---|---|---|---|---|---|---|
| `small_d01` | 4 / 64 / 96  | 0.21 M | 0.1 | 2500 | 1.9525 | 41.92 % | 7.10 |
| `big_d01`   | 8 / 64 / 128 | 0.41 M | 0.1 | 3000 | 1.7906 | 46.13 % | 6.05 |

**Takeaway:** at a fixed dropout and a comparable budget, the bigger model wins on every
metric — more capacity pays off once the corpus is this small and clean.

![Loss curve comparison](comparison_d01.png)

## Project Structure

```
.
├── train_gpt.py             # tokenizer + GPT model + optimizer + training loop
├── generate.py              # load a checkpoint and sample text with any prompt
├── evaluate.py              # top-k accuracy + perplexity over the full val set
├── compare_plot.py          # overlay loss curves from multiple runs
├── input.txt                # Tiny Shakespeare corpus (1,115,394 chars)
├── checkpoint_small_d01.pt  # best-val-loss weights (4 layers, 0.21 M params)
├── checkpoint_big_d01.pt    # best-val-loss weights (8 layers, 0.41 M params)
├── losses_small_d01.csv     # per-eval train/val loss and lr logs
├── losses_big_d01.csv
├── loss_curve_small_d01.png # per-run loss plots
├── loss_curve_big_d01.png
├── comparison_d01.png       # both runs overlaid
├── combined_d01.png
├── sample_small_d01.txt     # generated text samples
├── sample_big_d01.txt
└── .gitignore
```

- [`train_gpt.py`](train_gpt.py): Character tokenizer, GPT model, optimizer/LR schedule, and training loop.
- [`generate.py`](generate.py): Load a checkpoint and sample text with any prompt.
- [`evaluate.py`](evaluate.py): Top-1/3/5 accuracy and perplexity over the full validation set.
- [`compare_plot.py`](compare_plot.py): Overlay train/val loss curves from multiple runs.
- [`input.txt`](input.txt): Tiny Shakespeare corpus (1,115,394 characters).

## Setup

### 1. Clone the Repository

```sh
git clone https://github.com/neeraj40225/llm_from_scratch.git
cd llm_from_scratch
```

### 2. Install Python Dependencies

Python 3.10+ is required. It is recommended to use a virtual environment.

```sh
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install torch matplotlib
```

`matplotlib` is optional — it is only used for plotting loss curves.

### 3. (Optional) Use Your Own Data

The corpus is already included as `input.txt`. To train on a different text file,
pass `--data path/to/your.txt` — the tokenizer and vocabulary size are inferred
automatically.

### 4. Train a Model

```sh
# small model (default settings)
python train_gpt.py --tag my_small --max_iters 2500

# bigger model
python train_gpt.py --tag my_big --n_layer 8 --block_size 128 --max_iters 3000
```

Every run writes, tagged with `--tag`:

- `checkpoint_<tag>.pt` — best-validation-loss weights + config + vocab (saved automatically
  whenever the validation loss improves)
- `losses_<tag>.csv` — iteration, train loss, val loss, learning rate
- `loss_curve_<tag>.png` — train/val loss plot (if matplotlib is available)

## Usage

1. **Generate text** from a trained checkpoint with any prompt:

   ```sh
   python generate.py --checkpoint checkpoint_big_d01.pt \
       --prompts "ROMEO:" "JULIET:" --temperature 0.8 --top_k 40 --max_new_tokens 400
   ```

   Useful flags: `--temperature`, `--top_k`, `--max_new_tokens`, `--num_samples`, `--seed`.
   The device (CPU/CUDA) is detected automatically.

2. **Evaluate** one or more checkpoints on the validation set:

   ```sh
   python evaluate.py --checkpoints checkpoint_small_d01.pt checkpoint_big_d01.pt
   python evaluate.py --all        # evaluate every checkpoint_*.pt in the cwd
   ```

3. **Compare** the loss curves of multiple runs:

   ```sh
   python compare_plot.py --csvs losses_small_d01.csv losses_big_d01.csv --out comparison.png
   python compare_plot.py --all    # overlay every losses_*.csv in the cwd
   ```

## Sample Output

Excerpt from [`sample_big_d01.txt`](sample_big_d01.txt) (8 layers, 0.41 M params, 3000 CPU
iterations, temperature 0.8, top-k 40):

```
ROMEO:
My so man this from a that speak this suades.

MENENIUS:
You are her more as your sinesss at her poite.

ANIUS:
Perporse, the have your crime your signe,
Now sants acction worths on suck of and cites a do,
...
```

Honest read: at this training budget the model has clearly absorbed the *structure* of the
corpus — real character names, the `SPEAKER:` + line format, act-and-scene punctuation — but
the prose itself is not coherent yet. That gap between structure and meaning is exactly what
more iterations and capacity close.

## How it Works

### Tokenization

Character-level: every unique character in the corpus is one token (65 for Tiny
Shakespeare). No BPE, no subwords — the model sees raw characters and learns word and
phrase statistics on its own.

### Architecture

- **Embeddings:** token embedding + learned positional embedding, summed and dropped.
- **Blocks (pre-norm):** `LayerNorm → causal multi-head self-attention → residual`, then
  `LayerNorm → GELU MLP (4× expansion) → residual`.
- **Causal attention:** a single `c_attn` matrix produces Q/K/V, scaled dot-product
  attention with a lower-triangular mask — each position attends only to itself and the past.
- **Output:** final LayerNorm + linear head to logits, with **weight tying** — the output
  projection shares weights with the input embedding.
- **Initialization:** N(0, 0.02) everywhere; residual projections additionally scaled by
  `1/√(2·n_layer)` for stable training of deeper stacks.

### Training Recipe

| setting | default |
|---|---|
| optimizer | AdamW, betas `(0.9, 0.95)`, weight decay 0.1 (decoupled: none on biases/norms) |
| learning-rate schedule | linear warmup (100 iters) → cosine decay to `min_lr` |
| learning rate | 1e-3 → 1e-4 |
| gradient clipping | global norm 1.0 |
| batch size / context | 32 / 96 (both configurable) |
| evaluation | every 100 iters, 40 batches per split; best-val checkpoint saved |
| seed | 1337 (reproducible) |

Sampling is an autoregressive loop with temperature scaling and top-k filtering; the context
is cropped to `block_size` so long generations stay cheap.

## Reproducing the Runs in This Repo

```sh
python train_gpt.py --tag small_d01 --dropout 0.1 --max_iters 2500
python train_gpt.py --tag big_d01   --n_layer 8 --block_size 128 --dropout 0.1 --max_iters 3000

python evaluate.py --checkpoints checkpoint_small_d01.pt checkpoint_big_d01.pt
python compare_plot.py --csvs losses_small_d01.csv losses_big_d01.csv --out comparison_d01.png
```

## Requirements

- Python 3.10+
- [PyTorch](https://pytorch.org/) (CPU or CUDA)
- `matplotlib` (optional, for loss-curve plots)

## References

- Andrej Karpathy — [nanoGPT](https://github.com/karpathy/nanoGPT) and
  [Let's build GPT from scratch](https://www.youtube.com/watch?v=kCc8FmEb1nY) (structure and
  recipe for the from-scratch implementation)
- Tiny Shakespeare corpus:
  [https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)
- "Attention Is All You Need" — Vaswani et al., 2017

## License

This project is for academic and research purposes.

---

**LLM from Scratch** – Train your own GPT on a laptop, one character at a time.
