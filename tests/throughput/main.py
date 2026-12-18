"""Measure the throughput of Dataset.generate on a local Ray instance or a Ray cluster.

Each run (one calculation mode, number of tasks and feature) appends a row to a CSV file: the time
to the first sample, the throughput in a fixed time after it and the numbers of alive actors per
node. Combinations that the dataset rejects, e.g. time_data in wishart mode, are skipped.
"""

import argparse
import collections
import csv
import itertools
import json
import time
from pathlib import Path

import acoupipe.datasets

import ray
from ray.util.state import list_actors


def actors_per_node():
    """Return the numbers of alive SamplerActors on the nodes that run any, in descending order."""
    filters = [('class_name', '=', 'SamplerActor'), ('state', '=', 'ALIVE')]
    actors = list_actors(address=ray.get_runtime_context().gcs_address, filters=filters, limit=10_000)
    return sorted(collections.Counter(actor.node_id for actor in actors).values(), reverse=True)


def run(dataset, feature, f, seconds):
    """Return the time to the first sample, the throughput in the next seconds and the placement."""
    samples = dataset.generate(features=[feature], size=10**9, f=f, progress_bar=False)
    start = time.time()
    next(samples)
    first = time.time()
    count = 0
    while time.time() < first + seconds:
        next(samples)
        count += 1
    throughput = count / (time.time() - first)
    placement = actors_per_node()
    samples.close()  # stops the actors
    return round(first - start, 2), round(throughput, 1), placement


def main():
    """Run all combinations of modes, tasks and features and append the results to the CSV file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='DatasetSynthetic', help='class name in acoupipe.datasets')
    parser.add_argument('--kwargs', type=json.loads, default={}, help='further dataset arguments as JSON')
    parser.add_argument('--modes', nargs='+', default=['wishart'], choices=['welch', 'wishart', 'analytic'])
    parser.add_argument('--tasks', type=int, nargs='+', default=[1, 2, 4, 8])
    parser.add_argument('--features', nargs='+', default=['sourcemap', 'csm', 'time_data'])
    parser.add_argument('--f', type=float, help='frequency; default: all frequencies')
    parser.add_argument('--seconds', type=float, default=60, help='measuring time after the first sample')
    parser.add_argument('--samples-per-task', type=int, default=4, help='samples per remote call')
    parser.add_argument('--address', default='local', help='address of a running Ray cluster; default: new instance')
    parser.add_argument('--out', type=Path, default=Path(__file__).parent / 'results' / 'throughput.csv')
    args = parser.parse_args()
    ray.init(address=args.address)
    nodes = sum(node['Alive'] for node in ray.nodes())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for mode, tasks, feature in itertools.product(args.modes, args.tasks, args.features):
        dataset = getattr(acoupipe.datasets, args.dataset)(mode=mode, tasks=tasks, **args.kwargs)
        dataset.samples_per_task = args.samples_per_task
        try:
            first, throughput, placement = run(dataset, feature, args.f, args.seconds)
        except ValueError as error:
            print(f'skipped {mode}, {feature}: {error}')  # noqa: T201 (benchmark script)
            continue
        row = {
            'dataset': args.dataset, 'mode': mode, 'feature': feature, 'f': args.f, 'nodes': nodes, 'tasks': tasks,
            'seconds': args.seconds, 'samples_per_task': args.samples_per_task,
            'first_s': first, 'samples_per_s': throughput, 'actors_per_node': placement,
        }  # fmt: skip
        print(row, flush=True)  # noqa: T201 (benchmark script)
        new = not args.out.exists()
        with args.out.open('a', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=row)
            if new:
                writer.writeheader()
            writer.writerow(row)


if __name__ == '__main__':
    main()
