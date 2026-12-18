"""Measure the throughput of DatasetSynthetic.generate on a local Ray instance or a Ray cluster.

Each run (one number of tasks and one feature) appends a row to a CSV file: the setup, the time to
the first sample, the total time and the number of alive actors per node. The feature ``idx``
measures the sampling only.
"""

import argparse
import collections
import csv
import time
from pathlib import Path

from acoupipe.datasets.synthetic import DatasetSynthetic

import ray
from ray.util.state import list_actors


def actors_per_node():
    """Return the numbers of alive SamplerActors on the nodes that run any, in descending order."""
    filters = [('class_name', '=', 'SamplerActor'), ('state', '=', 'ALIVE')]
    actors = list_actors(address=ray.get_runtime_context().gcs_address, filters=filters, limit=10_000)
    return sorted(collections.Counter(actor.node_id for actor in actors).values(), reverse=True)


def run(tasks, feature, size, mode, f, samples_per_task, actor_cpus):
    """Generate size samples and return the result row."""
    remote_args = {} if actor_cpus is None else {'num_cpus': actor_cpus}
    dataset = DatasetSynthetic(mode=mode, tasks=tasks, samples_per_task=samples_per_task, remote_args=remote_args)
    start = time.time()
    for i, _ in enumerate(dataset.generate(features=[feature], size=size, f=f, progress_bar=False)):
        if i == 0:
            first = time.time() - start
        if i == size - 1:  # the actors are still alive
            placement = actors_per_node()
    total = time.time() - start
    return {
        'nodes': sum(node['Alive'] for node in ray.nodes()),
        'tasks': tasks, 'feature': feature, 'mode': mode, 'f': f, 'size': size,
        'samples_per_task': samples_per_task, 'actor_cpus': actor_cpus,
        'first_s': round(first, 2), 'total_s': round(total, 2), 'samples_per_s': round(size / total, 1),
        'actors_per_node': placement,
    }  # fmt: skip


def main():
    """Run all combinations of tasks and features and append the results to the CSV file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--address', default='local', help='address of a running Ray cluster; default: new instance')
    parser.add_argument('--tasks', type=int, nargs='+', default=[2, 4, 8])
    parser.add_argument('--features', nargs='+', default=['csm'], help='one run per feature')
    parser.add_argument('--size', type=int, default=1000, help='samples per run')
    parser.add_argument('--mode', default='wishart', choices=['welch', 'wishart', 'analytic'])
    parser.add_argument('--f', type=float, help='frequency; default: all frequencies')
    parser.add_argument('--samples-per-task', type=int, default=16)
    parser.add_argument('--actor-cpus', type=float, help="remote_args={'num_cpus': ...} of the actors")
    parser.add_argument('--out', type=Path, default=Path(__file__).parent / 'results' / 'throughput.csv')
    args = parser.parse_args()
    ray.init(address=args.address)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for tasks in args.tasks:
        for feature in args.features:
            row = run(tasks, feature, args.size, args.mode, args.f, args.samples_per_task, args.actor_cpus)
            print(row, flush=True)  # noqa: T201 (benchmark script)
            new = not args.out.exists()
            with args.out.open('a', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=row)
                if new:
                    writer.writeheader()
                writer.writerow(row)


if __name__ == '__main__':
    main()
