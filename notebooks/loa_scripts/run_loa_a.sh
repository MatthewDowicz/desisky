#!/bin/bash
export JAX_PLATFORMS=cpu
for job in loa_fig3_5 loa_fig7 loa_fig8_10 loa_fig19; do
  echo "=== $job start $(date)" >> /tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad/loa_a.log
  /home/mdowicz/miniconda3/envs/desisky_dev/bin/python /tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad/$job.py >> /tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad/loa_a.log 2>&1 || echo "=== $job FAILED" >> /tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad/loa_a.log
  echo "=== $job end $(date)" >> /tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad/loa_a.log
done
echo ALLDONE >> /tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad/loa_a.log
