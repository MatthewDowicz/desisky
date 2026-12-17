#!/bin/bash
# CPU-only runner for the revision scripts: ./run.sh s1_verify [s2_vae ...]; logs to paper_rev/logs/.
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
export LD_LIBRARY_PATH=/home/mdowicz/miniconda3/envs/desisky_dev/lib:$LD_LIBRARY_PATH
HERE=/home/mdowicz/desisky/notebooks/paper_rev
mkdir -p $HERE/logs
for job in "$@"; do
  echo "=== $job start $(date)" > $HERE/logs/$job.log
  PYTHONPATH=$HERE /home/mdowicz/miniconda3/envs/desisky_dev/bin/python -u $HERE/$job.py >> $HERE/logs/$job.log 2>&1 \
    && echo "=== $job OK $(date)" >> $HERE/logs/$job.log || echo "=== $job FAILED $(date)" >> $HERE/logs/$job.log
  tail -1 $HERE/logs/$job.log
done
