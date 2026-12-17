#!/bin/bash
export JAX_PLATFORMS=cpu
for job in loa_fig11_15 loa_fig16 loa_fig17_18; do
  echo "=== $job start $(date)" >> /tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad/loa_b.log
  /home/mdowicz/miniconda3/envs/desisky_dev/bin/python /tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad/$job.py >> /tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad/loa_b.log 2>&1 || echo "=== $job FAILED" >> /tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad/loa_b.log
  echo "=== $job end $(date)" >> /tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad/loa_b.log
done
echo ALLDONE >> /tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad/loa_b.log
