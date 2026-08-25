"""
generate.py -- load a checkpoint and sample text with any prompt.

    python generate.py --checkpoint checkpoint_big_d01.pt \
        --prompts "ROMEO:" "JULIET:" --temperature 0.8 --top_k 40 --max_new_tokens 400
"""
import argparse

import torch

from train_gpt import GPT, GPTConfig, CharTokenizer


def load_checkpoint(path: str, device: str):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    config: GPTConfig = ckpt["config"]
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    # rebuild a tokenizer from the saved vocab mapping
    chars = [ckpt["itos"][i] for i in range(config.vocab_size)]
    tokenizer = CharTokenizer("".join(chars))
    return model, tokenizer, config, ckpt


def main():
    p = argparse.ArgumentParser(description="Sample text from a trained checkpoint.")
    p.add_argument("--checkpoint", type=str, default="checkpoint.pt")
    p.add_argument("--prompts", nargs="+", default=["\n"], help="one or more prompts (default: newline)")
    p.add_argument("--max_new_tokens", type=int, default=400)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=40)
    p.add_argument("--num_samples", type=int, default=1)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer, config, ckpt = load_checkpoint(args.checkpoint, device)

    print(f"checkpoint: {args.checkpoint}")
    print(f"  config: layers={config.n_layer} embd={config.n_embd} ctx={config.block_size} "
          f"dropout={config.dropout} | iter={ckpt.get('iter')} best_val={ckpt.get('best_val_loss'):.4f}")
    print("=" * 72)

    for prompt in args.prompts:
        for _ in range(args.num_samples):
            ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
            out = model.generate(ids, args.max_new_tokens, args.temperature, args.top_k)
            print(f"--- prompt: {prompt!r} | temp={args.temperature} top_k={args.top_k} ---")
            print(tokenizer.decode(out[0]))
            print("=" * 72)


if __name__ == "__main__":
    main()
