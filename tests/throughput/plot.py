"""Plot the throughput over the tasks per feature: one figure per frequency, one panel per mode."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main():
    """Plot the results of main.py and save one figure per frequency."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path, nargs='?', default=Path(__file__).parent / 'results' / 'throughput.csv')
    parser.add_argument('--title', default='DatasetSynthetic', help='title prefix, e.g. with the CPU name')
    parser.add_argument('--out', type=Path, default=Path(), help='directory of the figures')
    args = parser.parse_args()
    results = pd.read_csv(args.csv)
    for f, by_f in results.groupby('f', dropna=False):
        modes = by_f.groupby('mode')
        fig, axes = plt.subplots(1, len(modes), figsize=(4 * len(modes), 4), squeeze=False)
        for ax, (mode, by_mode) in zip(axes[0], modes, strict=True):
            table = by_mode.pivot_table(index='tasks', columns='feature', values='samples_per_s')
            table.plot.bar(ax=ax, rot=0, title=f'calculation mode: {mode}')
            ax.set(xlabel='concurrent tasks', ylabel='throughput (samples/s)')
        frequency = 'all frequencies' if pd.isna(f) else f'f = {f:g} Hz'
        fig.suptitle(f'{args.title} ({frequency})')
        fig.tight_layout()
        fig.savefig(args.out / f'throughput_f{"None" if pd.isna(f) else f"{f:g}"}.png')


if __name__ == '__main__':
    main()
