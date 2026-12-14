"""Run the scripts in docs/source/contents/script and the examples of README.rst.

The figures of features.rst are created during the docs build by the Matplotlib ``.. plot::``
directive, which only warns about failing scripts. These tests make failing scripts fail the tests.
The examples of the MIRACLE and SRIRACHA datasets download several GB of data and only run if the
environment variable ``ACOUPIPE_TEST_DOWNLOADS`` is set.
"""

import os
import re
import runpy
import subprocess
import sys
from pathlib import Path

import matplotlib
import pytest

matplotlib.use('Agg')

import matplotlib.pyplot as plt  # noqa: E402

ROOT_DIR = Path(__file__).parents[1]
DOCS_DIR = ROOT_DIR / 'docs' / 'source' / 'contents'
SCRIPT_DIR = DOCS_DIR / 'script'
FEATURE_PLOTS = {
    name: func for name, func in runpy.run_path(str(SCRIPT_DIR / 'features.py')).items() if name.startswith('plot_')
}


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close('all')


@pytest.mark.parametrize('name', sorted(FEATURE_PLOTS))
def test_feature_figure(name):
    """Each figure function of features.py creates a figure."""
    FEATURE_PLOTS[name]()
    assert plt.get_fignums()


def test_feature_figures_used_in_docs_exist():
    """The plot directives in features.rst reference existing functions of features.py.

    The script paths are relative to plot_basedir (contents/script) in conf.py.
    """
    rst = (DOCS_DIR / 'datasets' / 'features.rst').read_text()
    referenced = re.findall(r'^\.\. plot:: (\S+) (\w+)$', rst, flags=re.MULTILINE)
    assert referenced
    for script, func in referenced:
        assert script == 'features.py'
        assert func in FEATURE_PLOTS


DOWNLOADS = pytest.mark.skipif(
    not os.environ.get('ACOUPIPE_TEST_DOWNLOADS'),
    reason='downloads datasets of several GB, set ACOUPIPE_TEST_DOWNLOADS=1 to run',
)


def _readme_examples():
    """Return the Python code blocks of README.rst."""
    blocks = re.findall(
        r'^\.\. code-block:: python\n\n((?:(?:   .*)?\n)+)', (ROOT_DIR / 'README.rst').read_text(), re.MULTILINE
    )
    return [re.sub(r'^   ', '', block, flags=re.MULTILINE) for block in blocks]


README_EXAMPLES = _readme_examples()


# small local Ray cluster as in tests/regression/multiprocessing/conftest.py, used by the examples
RAY_INIT = (
    "import ray\nray.init(address='local', num_cpus=2, include_dashboard=False, object_store_memory=256 * 1024**2)\n"
)


@pytest.mark.parametrize('index', [0, pytest.param(1, marks=DOWNLOADS)], ids=['DatasetSynthetic', 'DatasetSRIRACHA'])
def test_readme_example(index, tmp_path):
    """The Python examples of README.rst run (in a separate process, since they start Ray)."""
    assert len(README_EXAMPLES) == 2
    env = {**os.environ, 'NUMBA_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
    if sys.platform == 'darwin':
        # On macOS CI, raylet times out waiting for the metrics export port.
        env['RAY_enable_metrics_collection'] = '0'
    code = RAY_INIT + README_EXAMPLES[index]
    subprocess.run([sys.executable, '-c', code], cwd=tmp_path, env=env, check=True)  # noqa: S603


@DOWNLOADS
@pytest.mark.parametrize('script', ['experimental.py', 'sriracha.py'])
def test_dataset_download_example(script):
    """The MIRACLE and SRIRACHA examples run (without updating the figures of the docs)."""
    runpy.run_path(str(SCRIPT_DIR / script), run_name='docs_example')
