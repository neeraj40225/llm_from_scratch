"""
evaluate.py -- measure next-token top-k accuracy and perplexity over the FULL
validation set for one or more checkpoints.

    python evaluate.py --checkpoints checkpoint_small_d01.pt checkpoint_big_d02.pt
    python evaluate.py --all          # evaluate every checkpoint_*.pt in cwd
"""
import argparse
import glob

import torch

from train_gpt import GPT, GPTConfig, CharTokenizer, load_data


def load_checkpoint(path: str, device: str):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    config: GPTConfig = ckpt["config"]
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, config, ckpt


@torch.no_grad()
def evaluate(path: str, train_data, val_data, tokenizer, device, batch_size=32):
    model, config, ckpt = load_checkpoint(path, device)
    block = config.block_size
    V = config.vocab_size

    total = 0
    correct = {k: 0 for k in (1, 3, 5)}
    nll = 0.0

    # iterate the whole validation set in blocks
    for start in range(0, len(val_data) - block, block):
        x = val_data[start : start + block].unsqueeze(0).to(device)
        y = val_data[start + 1 : start + block + 1].unsqueeze(0).to(device)
        logits, loss = model(x, y)
        nll += loss.item() * y.numel()
        total += y.numel()

        # top-k accuracy on next-token predictions
        for k in correct:
            topk = torch.topk(logits, k, dim=-1).indices  # (1, block, k)
            correct[k] += (topk == y.unsqueeze(-1)).any(dim=-1).sum().item()

    avg_nll = nll / total
    ppl = torch.exp(torch.tensor(avg_nll)).item()
    res = {k: correct[k] / total * 100 for k in correct}
    return res, ppl, config, ckpt


def main():
    p = argparse.ArgumentParser(description="Evaluate checkpoints on the val set.")
    p.add_argument("--checkpoints", nargs="+", default=None, help="one or more .pt files")
    p.add_argument("--all", action="store_true", help="evaluate every checkpoint_*.pt in cwd")
    p.add_argument("--data", type=str, default="input.txt")
    p.add_argument("--batch_size", type=int, default=32)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.all:
        paths = sorted(glob.glob("checkpoint_*.pt"))
    else:
        paths = args.checkpoints or ["checkpoint.pt"]

    train_data, val_data, tokenizer = load_data(args.data)
    train_data = train_data.to(device)
    val_data = val_data.to(device)

    print(f"{'checkpoint':28s} {'params':>7s} {'top-1':>7s} {'top-3':>7s} {'top-5':>7s} {'ppl':>7s}")
    for path in paths:
        acc, ppl, config, ckpt = evaluate(path, train_data, val_data, tokenizer, device)
        n_params = sum(p.numel() for p in GPT(config).parameters())  # count from config
        print(f"{path:28s} {n_params/1e6:6.3f}M {acc[1]:6.2f}% {acc[3]:6.2f}% "
              f"{acc[5]:6.2f}% {ppl:7.2f}")


if __name__ == "__main__":
    main()
