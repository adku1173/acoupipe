#!/bin/bash
# Run main.py on a Ray cluster across all nodes of the job, set up as in the SLURM job script of the docs.
# Usage (from tests/throughput): sbatch --nodes=<N> throughput.sbatch [main.py options]
# Python: IMAGE=<image>.sif sbatch ... runs everything in a Singularity image, otherwise the activated environment.
# With many nodes, prefer the image: workers importing from a venv on a shared file system start slowly.
#SBATCH --job-name=acoupipe_throughput
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1
export NUMBA_CACHE_DIR=/tmp/numba_$USER RAY_AUTH_MODE=token
N=$SLURM_JOB_NUM_NODES
head_node=$(hostname)
ip_head=$(hostname -I | awk '{print $1}'):6379
wait_nodes() {  # until $1 nodes are alive; starting Ray (dashboard) from a shared file system can take > 20 s
  until $RUN python -c "import ray; ray.init('$ip_head'); assert sum(n['Alive'] for n in ray.nodes()) >= $1" \
    > /dev/null 2>&1; do sleep 5; done
}

RUN=${IMAGE:+singularity exec $IMAGE}
srun --nodes=$N --ntasks=$N --cpus-per-task=1 $RUN python -c "import acoupipe.datasets.synthetic"  # Numba cache
$RUN ray get-auth-token --generate > /dev/null
srun --nodes=1 --ntasks=1 --nodelist=$head_node $RUN ray start --head --block --port=6379 \
  --num-cpus=$SLURM_CPUS_PER_TASK --temp-dir=/tmp/ray_$USER &
wait_nodes 1
if [ $N -gt 1 ]; then
  srun --nodes=$((N - 1)) --ntasks=$((N - 1)) --exclude=$head_node $RUN ray start --address=$ip_head --block \
    --num-cpus=$SLURM_CPUS_PER_TASK &
  wait_nodes $N
fi

$RUN python -u $SLURM_SUBMIT_DIR/main.py --address=$ip_head "$@"

srun --overlap --nodes=$N --ntasks=$N $RUN bash -c "ray stop --force; rm -rf /tmp/ray_$USER /tmp/numba_$USER"
