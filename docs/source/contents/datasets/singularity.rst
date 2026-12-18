.. _hpc-singularity:

Simulation with Singularity on a High-Performance Cluster (HPC)
---------------------------------------------------------------

If you plan to simulate the data by means of multiple machines (e.g. on a high-performance cluster (HPC))
you can use the `Ray Cluster`_ interface.

If your HPC supports Singularity_ you can easily create a singularity image named `acoupipe.sif` by bootstrapping from an existing docker image from DockerHub_. E.g.:

.. code-block:: bash

    singularity build acoupipe.sif docker://adku1173/acoupipe:latest

Building the image requires internet access, which the compute nodes of an HPC often do not have.
In this case, build the image on a login node or on another machine and copy the file :code:`acoupipe.sif`
to the HPC. The image is a single file of about 0.4 GB.

The image contains the ``app/main.py`` script of the AcouPipe repository (see :doc:`docker`) under ``/app/main.py``.
It can be executed directly from the image. Since the image is read-only, the output file has to be
specified with the ``--name`` argument in this case.

Alternatively, e.g. to modify the script, copy it from the image (or from the ``app`` directory of the AcouPipe repository)
to the working directory and replace ``/app/main.py`` by ``$(pwd)/main.py`` in the job script below.
Without ``--name``, the dataset is then stored in ``$(pwd)/datasets``.

.. code-block:: bash

    singularity exec acoupipe.sif cp /app/main.py .

The following code snippet gives an example of a job script that can
be scheduled with the SLURM_ job manager and by using a Singularity_ image.
It starts one Ray process per node and simulates the dataset on all allocated CPU cores.

.. code-block:: bash

    #!/bin/bash
    #SBATCH --job-name=<your job name>
    #SBATCH --nodes=2 # two computational nodes
    #SBATCH --ntasks-per-node=1 # one Ray process per node, Ray manages the resources internally
    #SBATCH --cpus-per-task=16 # CPU cores per node available to Ray
    #SBATCH --time=01:00:00

    # limit the number of threads per Ray worker to avoid oversubscription
    export NUMBA_NUM_THREADS=1
    export OMP_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export BLIS_NUM_THREADS=1

    IMGNAME=<path to your image>/acoupipe.sif
    SIZE=<number of samples>

    worker_num=$((SLURM_JOB_NUM_NODES - 1)) # all nodes except the head node
    total_cores=$((SLURM_JOB_NUM_NODES * SLURM_CPUS_PER_TASK)) # CPU cores available to Ray

    head_node=$(hostname)
    port=6379
    ip_head=$(hostname -I | awk '{print $1}'):$port # first IP address of the head node
    echo "Ray head: $ip_head, worker nodes: $worker_num, total cores: $total_cores"

    # wait until $1 Ray nodes are running; their start can take longer than a fixed sleep
    wait_nodes() {
        until singularity exec $IMGNAME python -c "import ray; ray.init('$ip_head'); assert sum(n['Alive'] for n in ray.nodes()) >= $1" > /dev/null 2>&1; do sleep 5; done
    }

    # Compile and cache the Numba functions once on every node into a node-local cache
    # (the AcouPipe images already set this directory). Otherwise, the Ray workers
    # on a node compile them concurrently, which can crash the workers.
    export NUMBA_CACHE_DIR=/tmp/numba_cache
    srun --nodes=${SLURM_JOB_NUM_NODES} --ntasks=${SLURM_JOB_NUM_NODES} --cpus-per-task=1 singularity exec -B $(pwd) $IMGNAME python -c "import acoupipe.datasets.synthetic"

    # Ray authenticates all connections with a token. Create it once in ~/.ray/auth_token, which all nodes
    # read from the shared home directory. The output is discarded, since it contains the token.
    singularity exec $IMGNAME ray get-auth-token --generate > /dev/null

    # start the Ray head node on the node that executes this script
    srun --nodes=1 --ntasks=1 --cpus-per-task=${SLURM_CPUS_PER_TASK} --nodelist=${head_node} singularity exec -B $(pwd) $IMGNAME ray start --head --block --port=$port --num-cpus=${SLURM_CPUS_PER_TASK} &
    wait_nodes 1

    # start one Ray worker on each of the remaining nodes
    srun --nodes=${worker_num} --ntasks=${worker_num} --cpus-per-task=${SLURM_CPUS_PER_TASK} --exclude=${head_node} singularity exec -B $(pwd) $IMGNAME ray start --address=$ip_head --block --num-cpus=${SLURM_CPUS_PER_TASK} &
    wait_nodes ${SLURM_JOB_NUM_NODES}

    # simulate the dataset (see the docker section for further options of main.py)
    singularity exec -B $(pwd) $IMGNAME python -u /app/main.py --head=$ip_head --tasks=$total_cores --size=$SIZE --features csm --name=$(pwd)/dataset.h5

    # stop Ray on all nodes; --overlap shares the CPUs that the running Ray processes occupy
    srun --overlap --nodes=${SLURM_JOB_NUM_NODES} --ntasks=${SLURM_JOB_NUM_NODES} singularity exec $IMGNAME ray stop

The Ray processes would also be terminated by SLURM_ when the job script finishes. However, :code:`ray stop`
additionally removes the address of the cluster from the node-local file :code:`/tmp/ray/ray_current_cluster`.
Otherwise, a later :code:`ray.init()` without address on the same node tries to connect to the terminated cluster
and waits forever.

.. note::

    Prefer the image over a Python environment on a shared file system. Every Ray worker imports
    about 1500 Python modules at its start. From a shared file system, these imports slow down with
    the number of nodes that start workers at the same time. On a test cluster with 12 nodes,
    the first sample took 32 s with a shared virtual environment and 10 s with the image.

.. note::

    Ray only accepts connections with the authentication token in :code:`~/.ray/auth_token`. The job script
    assumes that the home directory is shared between all nodes, as usual on HPC systems. Otherwise, copy the
    token to the same path on every node or point the environment variable :code:`RAY_AUTH_TOKEN_PATH` to a
    shared file. Keep the token private, since it allows to run code in the Ray cluster.

.. warning::

    Ray starts several workers per node at the same time. If they compile Acoular's Numba functions
    into an empty cache concurrently, the cache can become inconsistent and the workers crash with
    :code:`LLVM ERROR: Symbol not found`. Therefore, the job script fills the cache on every node
    before starting Ray. Use a node-local :code:`NUMBA_CACHE_DIR` rather than a directory on a
    shared file system, which all nodes would write to at the same time.
