"""Figures of the feature documentation (features.rst).

Each ``plot_*`` function creates one figure. The figures are created during the docs build by the
``.. plot::`` directive of Matplotlib, and ``tests/test_docs_scripts.py`` runs all functions, so that
changes of AcouPipe that break the figures fail the tests.
"""

import acoular as ac
import matplotlib.pyplot as plt
import numpy as np

from acoupipe.datasets.synthetic import DatasetSynthetic

MODES = ['welch', 'analytic', 'wishart']


def _sample(mode, features, f=2000):
    """Return the sample with index 1 of the training split for a single frequency (or all if f is None)."""
    dataset = DatasetSynthetic(mode=mode)
    frequencies = None if f is None else [f]
    data = next(
        dataset.generate(
            features=features, split='training', size=1, f=frequencies, num=0, start_idx=1, progress_bar=False
        )
    )
    return dataset, data


def _plot_map(ax, dataset, sourcemap, **kwargs):
    """Plot a sound pressure level map with a dynamic range of 20 dB."""
    Lm = ac.L_p(sourcemap).T
    ax.imshow(Lm, vmax=Lm.max(), vmin=Lm.max() - 20, extent=dataset.config.grid.extent, origin='lower', **kwargs)


def _hide_ticks(ax):
    ax.set_xticks([])
    ax.set_yticks([])


def plot_targetmap():
    fig, ax = plt.subplots(1, 1, figsize=(3.5, 3.5))
    fig.suptitle('Target Sourcemap ($f=2000$ Hz, $J=5$)', fontsize=12)
    dataset, data = _sample('wishart', ['targetmap_analytic', 'f'])
    ax.set_title('targetmap_analytic')
    _plot_map(ax, dataset, data['targetmap_analytic'])


def plot_sourcemap():
    fig, axs = plt.subplots(1, 3, figsize=(9, 3), sharey=True, sharex=True)
    fig.suptitle('Sourcemap ($f=2000$ Hz, $J=5$)', fontsize=12)
    for ax, mode in zip(axs, MODES):
        dataset, data = _sample(mode, ['sourcemap', 'f'])
        ax.set_title(f'mode={mode}')
        _plot_map(ax, dataset, data['sourcemap'], interpolation='bicubic')


def plot_csm():
    fig, axs = plt.subplots(2, 3, figsize=(9, 6), sharey=True, sharex=True)
    fig.suptitle('CSM ($f=2000$ Hz, $J=5$)', fontsize=12)
    for i, mode in enumerate(MODES):
        _, data = _sample(mode, ['csm', 'f'])
        csm = data['csm'][0]
        axs[0, i].set_title(f'mode={mode}')
        axs[0, i].imshow(np.real(csm))
        axs[1, i].imshow(np.imag(csm))
        _hide_ticks(axs[0, i])
        _hide_ticks(axs[1, i])
    axs[0, 0].set_ylabel('Re')
    axs[1, 0].set_ylabel('Im')


def plot_csmtriu():
    fig, axs = plt.subplots(1, 3, figsize=(9, 3), sharey=True, sharex=True)
    fig.suptitle('compressed CSM ($f=2000$ Hz, $J=5$)', fontsize=12)
    for ax, mode in zip(axs, MODES):
        _, data = _sample(mode, ['csmtriu', 'f'])
        ax.set_title(f'mode={mode}')
        ax.imshow(np.real(data['csmtriu'][0]))
        _hide_ticks(ax)


def plot_eigmode():
    fig, axs = plt.subplots(1, 3, figsize=(9, 3), sharey=True, sharex=True)
    fig.suptitle('Eigenmodes ($f=2000$ Hz, $J=5$)', fontsize=12)
    for ax, mode in zip(axs, MODES):
        _, data = _sample(mode, ['eigmode', 'f'])
        # real part of the eigenvalue-scaled eigenvectors (columns sorted by ascending eigenvalue)
        ax.set_title(f'mode={mode}')
        ax.imshow(np.real(data['eigmode'][0]))
        _hide_ticks(ax)


def plot_eigval():
    fig, ax = plt.subplots(1, 1, figsize=(3, 3))
    fig.suptitle('CSM Eigenvalues ($f=2000$ Hz, $J=5$)', fontsize=10)
    for mode in MODES:
        _, data = _sample(mode, ['eigmode', 'f'])
        eigval = 10 * np.log10(np.linalg.norm(data['eigmode'][0], axis=0)[::-1])
        ax.plot(eigval, label=mode)
    ax.set_xlabel('Eigenvalue index')
    ax.set_ylabel('Eigenvalue (dB)')
    ax.legend()
    fig.tight_layout()


def plot_source_strength_analytic():
    fig, ax = plt.subplots(1, 1, figsize=(4, 4))
    fig.suptitle('Analytic Source Strength ($J=5$, idx=1)', fontsize=12)
    _, data = _sample('wishart', ['source_strength_analytic', 'f'], f=None)
    for j, source_strength in enumerate(data['source_strength_analytic'].T):
        ax.plot(data['f'], ac.L_p(source_strength), label=f'source {j + 1}')
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('Sound Pressure Level (dB)')
    ax.semilogx()
    ax.legend()
    fig.tight_layout()
