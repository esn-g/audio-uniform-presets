#!/usr/bin/env bash
# DDS bandwidth sweep: run a DDS experiment at several dds_bandwidth values
# (buffer from base.yaml). Writes one YAML per bandwidth under
# configs/experiments/dds_sweep/, then runs each through Docker sequentially.
# Compare via each run's metrics.csv (archive_size, n_new, mean_batch_density).
#
# Usage:
#   ./ops/run_dds_bandwidth_sweep.sh
#   SWEEP_N_ITER=100 ./ops/run_dds_bandwidth_sweep.sh   # short pilot
#   BANDWIDTHS="0.1 0.3 0.5" ./ops/run_dds_bandwidth_sweep.sh
#   DDS_BASE=dds_catcma.yaml ./ops/run_dds_bandwidth_sweep.sh   # default dds_cma.yaml
#   FORCE=1 ./ops/run_dds_bandwidth_sweep.sh

DEFAULT_GPU_DEVICES=0,1,2,3,4,5,6,7
BANDWIDTHS="${BANDWIDTHS:-0.15 0.25 0.5 1.0 2.0}"
SWEEP_N_ITER="${SWEEP_N_ITER:-}"
DDS_BASE="${DDS_BASE:-dds_cma.yaml}"
DDS_STEM="${DDS_BASE%.yaml}"
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

if [[ ! -f "${EXP_DIR}/dds/${DDS_BASE}" ]]; then
  echo "error: base experiment not found: ${EXP_DIR}/dds/${DDS_BASE}" >&2
  exit 1
fi
SWEEP_DIR="${EXP_DIR}/dds_sweep"
mkdir -p "$SWEEP_DIR"

echo "DDS bandwidth sweep | base=${DDS_BASE} | bandwidths=${BANDWIDTHS}"
for bw in $BANDWIDTHS; do
  run_name="${DDS_STEM}_bw$(echo "$bw" | tr '.' 'p')"
  config_path="${SWEEP_DIR}/${run_name}.yaml"
  {
    echo "extends: ../dds/${DDS_BASE}"
    echo "run_name: ${run_name}"
    echo "dds_bandwidth: ${bw}"
    if [[ -n "$SWEEP_N_ITER" ]]; then echo "n_iterations: ${SWEEP_N_ITER}"; fi
  } > "$config_path"
  run_config "$config_path" "bw=${bw}"
done

qd_summary
