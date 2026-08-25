"""
train_gpt.py -- GPT from scratch on Tiny Shakespeare.

A single-file, from-scratch implementation of a decoder-only transformer (GPT),
trained on the Tiny Shakespeare corpus (character-level tokenization).

    python train_gpt.py                                                    # small defaults
    python train_gpt.py --tag small_d01 --dropout 0.1 --max_iters 2500
    python train_gpt.py --tag big_d02  --n_layer 8 --block_size 128 \
                        --dropout 0.2 --max_iters 3000

Outputs (per run, tagged with --tag):
    checkpoint_<tag>.pt   best-validation-loss weights + config (self-describing)
    losses_<tag>.csv      iteration, train loss, val loss, lr
    loss_curve_<tag>.png  train/val loss plot (if matplotlib is available)
"""
import argparse
import math
import os
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

# --------------------------------------------------------------------------- #
# 1. Tokenization (character-level)
# --------------------------------------------------------------------------- #
class CharTokenizer:
    """Character-level tokenizer: each unique character is a token."""

    def __init__(self, text: str):
        self.chars = sorted(list(set(text)))
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return "".join(self.itos[i] for i in ids)


# --------------------------------------------------------------------------- #
# 2. Data loading
# --------------------------------------------------------------------------- #
def load_data(path: str):
    """Read the corpus, tokenize it, and return train/val tensors."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))            # 90% train / 10% val
    train_data, val_data = data[:n], data[n:]
    return train_data, val_data, tokenizer


def get_batch(split: str, train_data, val_data, block_size: int, batch_size: int,
              device: str):
    """Sample a batch of (x, y) pairs; y is x shifted one token to the right."""
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


# --------------------------------------------------------------------------- #
# 3. Model
# --------------------------------------------------------------------------- #
@dataclass
class GPTConfig:
    block_size: int = 96
    vocab_size: int = 65
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 64
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        # query/key/value projection in one matrix + output projection
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=True)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=True)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor):
        B, T, C = x.shape                                    # batch, time, channels
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)   # (B, nh, T, hd)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))  # (B, nh, T, T)
        # causal mask: each position can only attend to itself and the past
        mask = torch.tril(torch.ones(T, T, device=x.device)).view(1, 1, T, T)
        att = att.masked_fill(mask == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        y = att @ v                                           # (B, nh, T, hd)
        y = y.transpose(1, 2).contiguous().view(B, T, C)      # re-assemble heads
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    """Decoder block: LayerNorm -> causal MHA -> residual, then LN -> FFN -> residual."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),   # token embedding
            wpe=nn.Embedding(config.block_size, config.n_embd),   # positional embedding
            drop=nn.Dropout(config.dropout),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # weight tying: output projection shares weights with input embedding
        self.transformer.wte.weight = self.lm_head.weight

        # init
        self.apply(self._init_weights)
        # scale the residual projections (helps deeper models train stably)
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.config.block_size, f"sequence length {T} exceeds block_size {self.config.block_size}"
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        tok_emb = self.transformer.wte(idx)                    # (B, T, C)
        pos_emb = self.transformer.wpe(pos)                    # (T, C)
        x = self.transformer.drop(tok_emb + pos_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)                               # (B, T, vocab_size)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None):
        """Autoregressive sampling: repeatedly predict the next token and append it."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]          # crop to block_size
            logits, _ = self(idx_cond)                           # (B, T, V)
            logits = logits[:, -1, :] / max(temperature, 1e-8)   # last position, scaled
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)   # sample next token
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


# --------------------------------------------------------------------------- #
# 4. Optimizer + learning-rate schedule
# --------------------------------------------------------------------------- #
def configure_optimizer(model: GPT, weight_decay: float, lr: float):
    # weight decay only for 2-D+ weight matrices, not biases / norms.
    # (dedupe by id() because the tied lm_head.weight IS wte.weight)
    decay, no_decay = [], []
    seen = set()
    for pn, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        if pn.endswith("bias") or p.ndim < 2:
            no_decay.append(p)
        else:
            decay.append(p)
    optim_groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(optim_groups, lr=lr, betas=(0.9, 0.95))


def get_lr(it: int, max_lr: float, min_lr: float, warmup_iters: int, max_iters: int):
    """Linear warmup then cosine decay to min_lr."""
    if it < warmup_iters:
        return max_lr * (it + 1) / warmup_iters
    if it > max_iters:
        return min_lr
    ratio = (it - warmup_iters) / (max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, block_size, batch_size, device, eval_iters):
    out = {}
    model.eval()
    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(split, train_data, val_data, block_size, batch_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def count_params(model: GPT) -> int:
    return sum(p.numel() for p in model.parameters())


# --------------------------------------------------------------------------- #
# 5. Training loop
# --------------------------------------------------------------------------- #
def train(args):
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(args.num_threads)

    train_data, val_data, tokenizer = load_data(args.data)
    config = GPTConfig(
        block_size=args.block_size,
        vocab_size=tokenizer.vocab_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = GPT(config).to(device)
    n_params = count_params(model)
    print(f"[{args.tag}] device={device} | params={n_params/1e6:.3f}M | "
          f"layers={args.n_layer} embd={args.n_embd} ctx={args.block_size} "
          f"dropout={args.dropout} | vocab={config.vocab_size}")

    optimizer = configure_optimizer(model, args.weight_decay, args.lr)

    losses = []
    best_val = float("inf")
    t0 = time.time()
    for it in range(args.max_iters):
        lr = get_lr(it, args.lr, args.min_lr, args.warmup_iters, args.max_iters)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch("train", train_data, val_data, args.block_size, args.batch_size, device)
        logits, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if it % args.eval_interval == 0 or it == args.max_iters - 1:
            est = estimate_loss(model, train_data, val_data, args.block_size,
                                args.batch_size, device, args.eval_iters)
            losses.append((it, est["train"], est["val"], lr))
            dt = time.time() - t0
            ppl = math.exp(est["val"])
            print(f"[{args.tag}] iter {it:5d} | lr {lr:.4e} | train {est['train']:.4f} | "
                  f"val {est['val']:.4f} | ppl {ppl:.2f} | {dt:.1f}s elapsed")
            if est["val"] < best_val:
                best_val = est["val"]
                torch.save({
                    "model": model.state_dict(),
                    "config": config,
                    "itos": tokenizer.itos,
                    "iter": it,
                    "best_val_loss": best_val,
                    "tag": args.tag,
                }, f"checkpoint_{args.tag}.pt")
                print(f"    -> best checkpoint saved (val {best_val:.4f})")

    dt = time.time() - t0
    print(f"[{args.tag}] DONE in {dt/60:.1f} min | best val loss {best_val:.4f}")

    # save loss log + curve
    with open(f"losses_{args.tag}.csv", "w") as f:
        f.write("iter,train_loss,val_loss,lr\n")
        for it, tr, va, lr in losses:
            f.write(f"{it},{tr:.6f},{va:.6f},{lr:.6e}\n")
    print(f"[{args.tag}] wrote losses_{args.tag}.csv ({len(losses)} rows)")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        its = [r[0] for r in losses]
        plt.figure(figsize=(7, 4.5))
        plt.plot(its, [r[1] for r in losses], label="train", lw=2)
        plt.plot(its, [r[2] for r in losses], label="val", lw=2)
        plt.xlabel("iteration"); plt.ylabel("loss")
        plt.title(f"Loss curve — {args.tag} ({n_params/1e6:.2f}M params, dropout={args.dropout})")
        plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
        plt.savefig(f"loss_curve_{args.tag}.png", dpi=120)
        print(f"[{args.tag}] wrote loss_curve_{args.tag}.png")
    except Exception as e:
        print(f"[{args.tag}] matplotlib plot skipped: {e}")

    return model, tokenizer, config, best_val


# --------------------------------------------------------------------------- #
# 6. Entry point
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description="Train a from-scratch GPT on Tiny Shakespeare.")
    p.add_argument("--data", type=str, default="input.txt")
    p.add_argument("--tag", type=str, default="run", help="suffix for output filenames")
    p.add_argument("--max_iters", type=int, default=2500)
    p.add_argument("--eval_interval", type=int, default=100)
    p.add_argument("--eval_iters", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--block_size", type=int, default=96)
    p.add_argument("--n_layer", type=int, default=4)
    p.add_argument("--n_head", type=int, default=4)
    p.add_argument("--n_embd", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min_lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--warmup_iters", type=int, default=100)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--num_threads", type=int, default=os.cpu_count() or 1)
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
