"""
compare_plot.py -- overlay loss curves from multiple runs.

    python compare_plot.py --csvs losses_small_d01.csv losses_big_d01.csv ...
    python compare_plot.py --all       # overlay every losses_*.csv in cwd
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(path):
    iters, train, val = [], [], []
    with open(path) as f:
        header = f.readline()
        for line in f:
            parts = line.strip().split(",")
            if len(parts) < 3:
                continue
            iters.append(int(parts[0]))
            train.append(float(parts[1]))
            val.append(float(parts[2]))
    return iters, train, val


def main():
    p = argparse.ArgumentParser(description="Overlay loss curves.")
    p.add_argument("--csvs", nargs="+", default=None)
    p.add_argument("--all", action="store_true")
    p.add_argument("--out", type=str, default="comparison.png")
    args = p.parse_args()

    if args.all:
        csvs = sorted(glob.glob("losses_*.csv"))
    else:
        csvs = args.csvs or []

    colors = plt.cm.viridis([i / max(len(csvs) - 1, 1) for i in range(len(csvs))])
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    for path, color in zip(csvs, colors):
        tag = os.path.basename(path).replace("losses_", "").replace(".csv", "")
        iters, train, val = read_csv(path)
        axes[0].plot(iters, train, label=tag, color=color, lw=2)
        axes[1].plot(iters, val, label=tag, color=color, lw=2)

    axes[0].set_title("Train loss"); axes[1].set_title("Validation loss")
    for ax in axes:
        ax.set_xlabel("iteration"); ax.set_ylabel("loss")
        ax.grid(alpha=0.3); ax.legend()
    fig.suptitle("GPT-from-scratch on Tiny Shakespeare — comparison")
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
