#!/usr/bin/env bash
# Run every diversity-only experiment (ns_*, baselines, dds_*) through Docker,
# sequentially. Needs a built image (ops/RUNBOOK.md). Works from any directory.
#
# Usage:
#   ./ops/run_all_ns_dds.sh                 # run everything not already finished
#   FORCE=1 ./ops/run_all_ns_dds.sh         # re-run finished experiments too
#   NO_GPU=1 ./ops/run_all_ns_dds.sh        # CPU-only host
#   IMAGE=my_image GPU_DEVICES=1 ./ops/run_all_ns_dds.sh
#
# Safe to re-run: finished experiments (final archive on disk) are skipped.

DEFAULT_GPU_DEVICES=0,1,2,3,4,5,6,7
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

for cfg in \
  ns/ns_cma_nov ns/ns_cma_rd ns/ns_cma_2imp \
  ns/ns_catcma_nov ns/ns_catcma_rd ns/ns_catcma_2imp \
  baselines/ns_random baselines/ns_uniform \
  dds/dds_cma dds/dds_catcma
do
  run_config "${EXP_DIR}/${cfg}.yaml" "$cfg"
done

qd_summary
