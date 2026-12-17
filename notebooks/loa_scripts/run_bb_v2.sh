#!/bin/bash
export JAX_PLATFORMS=cpu
cd /home/mdowicz/desisky
echo "=== broadband v2 start $(date)" >> /tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad/bb_v2.log
/home/mdowicz/miniconda3/envs/desisky_dev/bin/python -m desisky.scripts.train_broadband --data-path notebooks/metadata_moon.csv --epochs 500 --learning-rate 1e-3 --run-name broadband_moon_v2 --save-dir notebooks --print-every 50 >> /tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad/bb_v2.log 2>&1 || echo "=== FAILED" >> /tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad/bb_v2.log
echo "=== broadband v2 end $(date)" >> /tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad/bb_v2.log; echo ALLDONE >> /tmp/claude-1002/-home-mdowicz/dd774fe1-2067-416c-8ac2-d78f7e7ad21c/scratchpad/bb_v2.log
