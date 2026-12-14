Simulation with Docker
---------------------------------

Creating and saving the dataset as a file is made simple by utilizing an existing Docker image available on DockerHub_. Begin by pulling one of the existing images using the following command:

.. code-block:: bash

    docker pull adku1173/acoupipe:latest

This image encompasses the simulation source code along with an up-to-date version of Acoular_ and **AcouPipe**.
Tensorflow_ is not included. It has to be installed additionally to store datasets in the TFRecord format (:code:`--format tfrecord`).

The simulation is started with the ``app/main.py`` script of the AcouPipe repository, which is also contained in the image under ``/app/main.py``.
Since the current working directory is bound to ``/app`` below, copy the script to the current working directory first,
either from the ``app`` directory of the AcouPipe repository or from the image:

.. code-block:: bash

    docker run --rm --user "$(id -u)":"$(id -g)" -v $(pwd):/out adku1173/acoupipe:latest cp /app/main.py /out/

To initiate the dataset generation, run a Docker container with the following command:

.. code-block:: bash

    SPLIT='training'
    SIZE=<enter desired size of the dataset>
    NTASKS=<enter the number of parallel tasks> # should match the number of CPUs on the host
    SHM_SIZE=<more than 30% of the RAM of the host, e.g. 16g for 48 GB of RAM>
    
    docker run -e NUMBA_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 --shm-size=$SHM_SIZE -it --user "$(id -u)":"$(id -g)" -v $(pwd):/app adku1173/acoupipe:latest python /app/main.py --tasks=$NTASKS --size=$SIZE --split=$SPLIT --features 'csm'

Take note that the current user on the host is specified as the user of the Docker environment using the additional argument :code:`--user "$(id -u)":"$(id -g)"`. Running the container as a root user is not recommended. It's essential to bind a directory where the dataset files are stored to the container. With the command :code:`-v $(pwd):/app`, the current working directory on Linux or macOS hosts is bound.

The simulation is capable of running on multiple CPU threads concurrently, enhancing computation speed. Users can specify the exact number of threads using the :code:`--tasks` argument. For demonstration purposes, the script calculates the training split.

.. warning::

    To prevent thread overloading caused by multiple parallel processes, pass
    :code:`NUMBA_NUM_THREADS=1`, :code:`OMP_NUM_THREADS=1`, :code:`OPENBLAS_NUM_THREADS=1` and
    :code:`MKL_NUM_THREADS=1` to the container as shown above, see :ref:`parallel-generation`.

Ray_ keeps the calculated samples in an object store in the shared memory :code:`/dev/shm`, which by default
takes 30% of the RAM. Docker limits :code:`/dev/shm` to 64 MB, so Ray falls back to a slower directory on disk and
warns about it. Therefore, the shared memory is increased with :code:`--shm-size` to more than 30% of the RAM.
The shared memory only occupies RAM when it is used.

After starting the main script, a progress bar should appear that logs the current simulation status:

.. code-block:: bash

    1%|█▍                           | 83/10000 [01:04<1:40:35,  1.64it/s]

It is possible to view the CPU usage in a dashboard application served by the Ray_ API when running the simulation
on multiple CPU threads. By default, the dashboard only listens inside the container. To access it from the host,
let the dashboard listen on all interfaces of the container with :code:`--dashboard_host=0.0.0.0` and forward its
TCP port to the host with :code:`-p 127.0.0.1:8265:8265`:

.. code-block:: bash

    docker run -p 127.0.0.1:8265:8265 -e NUMBA_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 --shm-size=$SHM_SIZE -it --user "$(id -u)":"$(id -g)" -v $(pwd):/app adku1173/acoupipe:latest python /app/main.py --tasks=$NTASKS --size=$SIZE --split=$SPLIT --features 'csm' --dashboard_host=0.0.0.0

The prefix :code:`127.0.0.1` forwards the port only to the host itself. The dashboard has no access control and allows to
submit jobs to Ray, so do not forward it to other network interfaces.
One can open the dashboard by accessing the web address http://127.0.0.1:8265 which should display the following web interface


.. figure:: ../../_static/dashboard.png
    :width: 780


The main.py script has some further command line options that can be used to influence the simulation process:


.. code-block:: bash
    :caption: command line arguments of the main.py script

    usage: main.py [-h] [--dataset {DatasetSynthetic,DatasetMIRACLE}] [--name NAME]
               [--features {time_data,csm,csmtriu,sourcemap,eigmode,spectrogram,loc,source_strength_analytic,source_strength_estimated,noise_strength_analytic,noise_strength_estimated} [{time_data,csm,csmtriu,sourcemap,eigmode,spectrogram,loc,source_strength_analytic,source_strength_estimated,noise_strength_analytic,noise_strength_estimated} ...]]
               [--mode {welch,wishart,analytic}] [--format {tfrecord,h5}] [--f F [F ...]] [--num NUM]
               [--split {training,validation,test}] --size SIZE [--start_idx START_IDX] [--tasks TASKS]
               [--head HEAD] [--dashboard_host DASHBOARD_HOST] [--log]

    options:
    -h, --help            show this help message and exit
    --dataset {DatasetSynthetic,DatasetMIRACLE}
                            Which dataset to compute. Default is 'DatasetSynthetic'
    --name NAME           filename of simulated data. If 'None' a filename is given and the file is
                            stored under './datasets'
    --features {time_data,csm,csmtriu,sourcemap,eigmode,spectrogram,loc,source_strength_analytic,source_strength_estimated,noise_strength_analytic,noise_strength_estimated} [{time_data,csm,csmtriu,sourcemap,eigmode,spectrogram,loc,source_strength_analytic,source_strength_estimated,noise_strength_analytic,noise_strength_estimated} ...]
                            Features included in the dataset. Default is the cross-spectral matrix 'csm'
    --mode {welch,wishart,analytic}
                            Calculation mode of the underlying Cross-spectral matrix. Default is 'welch'
    --format {tfrecord,h5}
                            Desired file format to store the datasets. Defaults to '.h5' format
    --f F [F ...]         frequency or frequencies included by the features and labels. Default is 'None'
                            (all frequencies included)
    --num NUM             bandwidth of the considered frequencies. Default is single frequency line(s)
    --split {training,validation,test}
                            Which dataset split to compute ('training' or 'validation' or 'test')
    --size SIZE           Total number of samples to simulate
    --start_idx START_IDX
                            Start simulation at a specific sample of the dataset. Default: 0
    --tasks TASKS         Number of asynchronous tasks. Defaults to '1' (non-distributed)
    --head HEAD           Address of the head node of an existing Ray cluster (e.g. '10.0.0.1:6379'). Only
                            used if tasks > 1. Default: 'local', which starts a new local Ray instance.
    --dashboard_host DASHBOARD_HOST
                            Host of the Ray dashboard if a local Ray instance is started (tasks > 1 without
                            --head). Default: '127.0.0.1'. Use '0.0.0.0' inside a Docker container to forward
                            the dashboard port.
    --log                 Whether to log timing statistics. Only for internal use.
