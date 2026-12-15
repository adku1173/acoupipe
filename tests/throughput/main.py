"""Throughput benchmark script for acoupipe dataset generation."""

import argparse
import logging
import shutil
import socket
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from time import time

import numba as nb
import pandas as pd
import ray

logger = logging.getLogger(__name__)


def get_dataset(dataset, **kwargs):
    """Return the dataset instance for the given dataset name."""
    if dataset == 'DatasetSynthetic':
        from acoupipe.datasets.synthetic import DatasetSynthetic as Dataset  # noqa: PLC0415

        kwargs.pop('srir_dir')
        return Dataset(**kwargs)
    if dataset == 'DatasetMIRACLE':
        from acoupipe.datasets import DatasetMIRACLE as Dataset  # noqa: PLC0415

        return Dataset(**kwargs)
    msg = f'Dataset {dataset} not recognized.'
    raise ValueError(msg)


def get_method(method):
    """Return the timing function for the given method name."""
    if method == 'generate':
        return time_generate
    if method == 'tfdataset':
        return time_tfdataset
    if method == 'save_h5':
        return time_save_h5
    if method == 'save_tfrecord':
        return time_save_tfrecord
    msg = f'Method {method} not recognized.'
    raise ValueError(msg)


def create_filename():
    """Create the output file name for the benchmark results."""
    dirpath = Path(__file__).parent.absolute()
    timestamp = datetime.now(tz=UTC).strftime('%d-%b-%Y')
    name = f'throughput_{socket.gethostname()}_{timestamp}.pkl'
    return dirpath / 'results' / name


def time_generate(dataset, **kwargs):
    """Measure startup and run time of the generate method."""
    gen = dataset.generate(split='training', progress_bar=False, **kwargs)
    t1 = time()
    next(gen)
    t_startup = time() - t1
    t1 = time()
    for _ in gen:
        pass
    t = time() - t1
    return t_startup, t


def time_tfdataset(dataset, **kwargs):
    """Measure startup and run time of the get_tf_dataset method."""
    gen = iter(dataset.get_tf_dataset(split='training', progress_bar=False, **kwargs))
    t1 = time()
    next(gen)
    t_startup = time() - t1
    t1 = time()
    for _ in gen:
        pass
    t = time() - t1
    return t_startup, t


def time_save_h5(dataset, **kwargs):
    """Measure the run time of the save_h5 method."""
    tmp_dir = Path(tempfile.mkdtemp())
    name = tmp_dir / 'dataset.h5'
    t1 = time()
    dataset.save_h5(split='training', name=name, progress_bar=False, **kwargs)
    t = time() - t1
    shutil.rmtree(tmp_dir)
    return None, t


def time_save_tfrecord(dataset, **kwargs):
    """Measure the run time of the save_tfrecord method."""
    tmp_dir = Path(tempfile.mkdtemp())
    name = tmp_dir / 'dataset.tfrecord'
    t1 = time()
    dataset.save_tfrecord(split='training', name=name, progress_bar=False, **kwargs)
    t = time() - t1
    shutil.rmtree(tmp_dir)
    return None, t


def main(datasets, methods, modes, task_list, features, size, freqs, head, srirdir, loglevel):
    """Run the throughput benchmark over the given datasets, methods, modes and task counts."""
    logging.basicConfig(level=loglevel)
    logger.info('Running throughput test on %s', socket.gethostname())
    logger.info('Numba threading layer: %s', nb.config.THREADING_LAYER)
    filename = create_filename()
    for dataset_name in datasets:
        for method_name in methods:
            for mode in modes:
                for tasks in task_list:
                    for feature in features:
                        for f in freqs:
                            if (mode != 'welch' and 'time_data' in feature) or (
                                mode != 'welch' and 'spectrogram' in feature
                            ):
                                continue

                            logger.info('---------------------------------------------------')
                            logger.info('Running %s %s %s %s %s %s', dataset_name, method_name, mode, tasks, feature, f)
                            logger.info('---------------------------------------------------')

                            if tasks > 1:
                                logger.info('Starting ray cluster with head node %s', head)
                                ray.init(head, log_to_driver=False)

                            # create dataset
                            feat = [] if feature == 'None' else [feature]

                            dataset = get_dataset(dataset_name, mode=mode, tasks=tasks, srir_dir=srirdir)
                            method = get_method(method_name)
                            # run method
                            initial_size = size * tasks  # scale the initial size with the number of tasks
                            t_startup, t = method(dataset, features=feat, f=f, size=initial_size + 1)
                            # collect data and save to dataframe
                            throughput = initial_size / t
                            logger.info('Startup time: %s s', t_startup)
                            logger.info('Throughput: %s samples/s', throughput)
                            data = [
                                [
                                    dataset_name,
                                    method_name,
                                    mode,
                                    feature,
                                    f,
                                    initial_size,
                                    throughput,
                                    tasks,
                                    t_startup,
                                    t,
                                    head,
                                ]
                            ]
                            if filename.exists():
                                df = pd.read_pickle(filename)  # noqa: S301 (own benchmark results)
                                # add pandas row
                                df.loc[len(df)] = data[0]
                                df.to_pickle(filename)
                            else:
                                df = pd.DataFrame(
                                    columns=[
                                        'dataset',
                                        'method',
                                        'mode',
                                        'feature',
                                        'f',
                                        'size',
                                        'throughput',
                                        'tasks',
                                        'startup_time',
                                        'time',
                                        'head',
                                    ],
                                    data=data,
                                )
                                df.to_pickle(filename)
                            if tasks > 1:
                                logger.info('Shutting down ray cluster with head node %s', head)
                                ray.shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--datasets', type=str, nargs='+', default=['DatasetSynthetic'], choices=['DatasetSynthetic', 'DatasetMIRACLE']
    )
    parser.add_argument('--task_list', type=int, nargs='+', default=[1])
    parser.add_argument(
        '--features',
        type=str,
        nargs='+',
        default=['spectrogram', 'sourcemap', 'csmtriu', 'csm', 'eigmode', 'time_data'],
    )
    parser.add_argument('--methods', type=str, nargs='+', default=['generate'])
    parser.add_argument(
        '--freqs',
        type=float,
        nargs='+',
        default=[4000, None],
        help='frequency or frequencies included by the features and labels. '
        "Default is 'None' (all frequencies included)",
    )
    parser.add_argument('--size', type=int, default=100, help='Total number of samples to simulate')
    parser.add_argument('--modes', type=str, default=['welch', 'wishart', 'analytic'], nargs='+')
    parser.add_argument(
        '--head',
        type=str,
        default=None,
        help='IP address of the head node in the ray cluster. Only necessary when running in distributed mode.',
    )
    parser.add_argument(
        '--srirdir', type=str, default=None, help='Path to the SRIR directory (only necessary for DatasetMIRACLE)'
    )
    parser.add_argument(
        '--loglevel', type=str, default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
    )
    # parse and execute main function
    kwargs = vars(parser.parse_args())
    main(**kwargs)
