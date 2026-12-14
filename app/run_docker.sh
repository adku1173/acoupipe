#!/bin/sh

# example docker shell script

SPLIT='training'
#SIZE=<enter desired size of the dataset>
SIZE=1000
#NTASKS=<enter the number of parallel tasks> # should match the number of CPUs on the host
NTASKS=2
# more than 30% of the RAM of the host for the Ray object store
SHM_SIZE=16g

docker run -p 127.0.0.1:8265:8265 -e NUMBA_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 --shm-size=$SHM_SIZE -it --user "$(id -u)":"$(id -g)" -v $(pwd):/app adku1173/acoupipe:latest-full python /app/main.py --tasks=$NTASKS --size=$SIZE --split=$SPLIT --features 'csm' --dashboard_host=0.0.0.0

