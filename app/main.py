"""Command line interface for generating acoupipe datasets."""

import argparse
import logging
import os
from datetime import UTC, datetime
from pathlib import Path


def _create_filename(dataset, split, size, start_idx, file_format):
    """Create the default output file name for a dataset generation run."""
    dirpath = Path(__file__).parent.absolute() / 'datasets'
    if not dirpath.exists():
        dirpath.mkdir()
    name = f'{dataset}_{split}_'
    name += f'{start_idx + 1}-{start_idx + size}_'
    name += f'{datetime.now(tz=UTC).strftime("%d-%b-%Y")}'
    name += f'.{file_format}'
    return dirpath / name


def main(dataset, mode, split, size, features, f, num, start_idx, tasks, head, dashboard_host, name, file_format, log):
    """Generate a dataset with the given settings and save it to a file."""
    if log:
        logging.basicConfig(level=logging.INFO)

    if dataset == 'DatasetSynthetic':
        from acoupipe.datasets.synthetic import DatasetSynthetic as Dataset  # noqa: PLC0415
    elif dataset == 'DatasetMIRACLE':
        from acoupipe.datasets import DatasetMIRACLE as Dataset  # noqa: PLC0415

    # create filename if not given
    if name is None:
        name = _create_filename(dataset, split, size, start_idx, file_format)

    if tasks > 1:
        import ray  # noqa: PLC0415

        ray.init(address=head, dashboard_host=dashboard_host, log_to_driver=log)

    # save file
    if file_format == 'h5':
        Dataset(tasks=tasks, mode=mode).save_h5(
            features=features,
            f=f,
            num=num,
            split=split,
            start_idx=start_idx,
            size=size,
            name=name,
        )
    elif file_format == 'tfrecord':
        Dataset(tasks=tasks, mode=mode).save_tfrecord(
            features=features,
            f=f,
            num=num,
            split=split,
            start_idx=start_idx,
            size=size,
            name=name,
        )


if __name__ == '__main__':
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--dataset',
        type=str,
        default='DatasetSynthetic',
        choices=['DatasetSynthetic', 'DatasetMIRACLE'],
        help="Which dataset to compute. Default is 'DatasetSynthetic'",
    )
    parser.add_argument(
        '--name',
        type=str,
        default=None,
        help="filename of simulated data. If 'None' a filename is given and the file is stored under './datasets'",
    )
    parser.add_argument(
        '--features',
        nargs='+',
        default=[],
        choices=[
            'time_data',
            'csm',
            'csmtriu',
            'sourcemap',
            'eigmode',
            'spectrogram',
            'loc',
            'source_strength_analytic',
            'source_strength_estimated',
            'noise_strength_analytic',
            'noise_strength_estimated',
        ],
        help="Features included in the dataset. Default is the cross-spectral matrix 'csm'",
    )
    parser.add_argument(
        '--mode',
        type=str,
        default='welch',
        choices=['welch', 'wishart', 'analytic'],
        help="Calculation mode of the underlying Cross-spectral matrix. Default is 'welch'",
    )
    parser.add_argument(
        '--format',
        dest='file_format',
        type=str,
        default='h5',
        choices=['tfrecord', 'h5'],
        help="Desired file format to store the datasets. Defaults to '.h5' format",
    )
    parser.add_argument(
        '--f',
        type=float,
        nargs='+',
        default=None,
        help='frequency or frequencies included by the features and labels. '
        "Default is 'None' (all frequencies included)",
    )
    parser.add_argument(
        '--num',
        type=int,
        default=0,
        help='bandwidth of the considered frequencies. Default is single frequency line(s)',
    )
    parser.add_argument(
        '--split',
        type=str,
        default='training',
        choices=['training', 'validation', 'test'],
        help="Which dataset split to compute ('training' or 'validation' or 'test')",
    )
    parser.add_argument('--size', type=int, required=True, help='Total number of samples to simulate')
    parser.add_argument(
        '--start_idx',
        type=int,
        default=0,
        help='Start simulation at a specific sample of the dataset. Default: 0',
    )
    parser.add_argument(
        '--tasks',
        type=int,
        default=1,
        help="Number of asynchronous tasks. Defaults to '1' (non-distributed)",
    )
    parser.add_argument(
        '--head',
        type=str,
        default='local',
        help="Address of the head node of an existing Ray cluster (e.g. '10.0.0.1:6379'). "
        "Only used if tasks > 1. Default: 'local', which starts a new local Ray instance.",
    )
    parser.add_argument(
        '--dashboard_host',
        type=str,
        default='127.0.0.1',
        help='Host of the Ray dashboard if a local Ray instance is started (tasks > 1 without --head). '
        "Default: '127.0.0.1'. Use '0.0.0.0' inside a Docker container to forward the dashboard port.",
    )
    parser.add_argument('--log', action='store_true', help='Whether to log timing statistics. Only for internal use.')

    # parse and execute main function
    kwargs = vars(parser.parse_args())
    main(**kwargs)
