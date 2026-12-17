#!/bin/bash
export JAX_PLATFORMS=cpu
echo "=== loa_sec6 start $(date)" >> /tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad/loa_c.log
/home/mdowicz/miniconda3/envs/desisky_dev/bin/python /tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad/loa_sec6.py >> /tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad/loa_c.log 2>&1 || echo "=== loa_sec6 FAILED" >> /tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad/loa_c.log
echo "=== loa_sec6 end $(date)" >> /tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad/loa_c.log
echo ALLDONE >> /tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad/loa_c.log
