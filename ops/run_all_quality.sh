#!/usr/bin/env bash
# Run every quality-objective experiment (nslc_*, nslc baseline, cmamae_*)
# through Docker, sequentially. Needs an image built from the current
# requirements.txt (torchcrepe + pyloudnorm). Works from any directory.
#
# Usage:
#   ./ops/run_all_quality.sh
#   FORCE=1 ./ops/run_all_quality.sh
#   GPU_DEVICES=3,4,5 ./ops/run_all_quality.sh   # default: 0,1,2,3,4,5,6,7
#
# Inside the container the exposed GPUs renumber to cuda:0..k-1: CLAP runs on
# cuda:0 and the torchcrepe pitch pool (quality.crepe_devices: auto) takes the
# rest — expose >=2 GPUs to get pitch off the CLAP GPU.
#
# Safe to re-run: finished experiments (final archive on disk) are skipped.

DEFAULT_GPU_DEVICES=0,1,2,3,4,5,6,7
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

for cfg in \
  nslc/nslc_cma_2imp nslc/nslc_cma_2rd \
  nslc/nslc_catcma_2imp nslc/nslc_catcma_2rd \
  baselines/nslc_random \
  cmamae/cmamae_cma cmamae/cmamae_catcma
do
  run_config "${EXP_DIR}/${cfg}.yaml" "$cfg"
done

qd_summary
