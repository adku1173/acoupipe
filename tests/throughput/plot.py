"""Plot the throughput per feature: one figure per dataset and frequency, one panel per mode."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    """Plot the results of main.py and save one figure per dataset and frequency."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path, nargs='?', default=Path(__file__).parent / 'results' / 'throughput.csv')
    parser.add_argument('--x', default='tasks', choices=['tasks', 'nodes'], help='x-axis')
    parser.add_argument('--machine', default='', help='appended to the title, e.g. the CPU name')
    parser.add_argument('--out', type=Path, default=Path(), help='directory of the figures')
    args = parser.parse_args()
    for (dataset, f), results in pd.read_csv(args.csv).groupby(['dataset', 'f'], dropna=False):
        modes = results.groupby('mode', sort=False)  # in the order of the measurements
        fig, axes = plt.subplots(1, len(modes), figsize=(4 * len(modes), 4), squeeze=False)
        for ax, (mode, by_mode) in zip(axes[0], modes, strict=True):
            table = by_mode.pivot_table(index=args.x, columns='feature', values='samples_per_s')
            table[by_mode['feature'].unique()].plot.bar(ax=ax, rot=0, title=f'calculation mode: {mode}')
            ax.set(xlabel='concurrent tasks' if args.x == 'tasks' else 'compute nodes', ylabel='samples/s')
        frequency = 'all frequencies' if pd.isna(f) else f'f = {f:g} Hz'
        fig.suptitle(f'{dataset} ({frequency}) {args.machine}')
        fig.tight_layout()
        fig.savefig(args.out / f'{dataset}_{args.x}_f{"None" if pd.isna(f) else f"{f:g}"}.png')


if __name__ == '__main__':
    main()
