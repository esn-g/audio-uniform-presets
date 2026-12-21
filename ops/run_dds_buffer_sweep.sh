#!/usr/bin/env bash
# DDS buffer-size sweep at a fixed dds_bandwidth (pick it with
# run_dds_bandwidth_sweep.sh). Writes one YAML per buffer under
# configs/experiments/dds_sweep/, then runs each through Docker sequentially.
# Compare via each run's metrics.csv (archive_size, n_new, mean_batch_density).
#
# Usage:
#   ./ops/run_dds_buffer_sweep.sh
#   FIXED_BANDWIDTH=0.25 ./ops/run_dds_buffer_sweep.sh   # default 0.5
#   BUFFERS="5000 10000" ./ops/run_dds_buffer_sweep.sh
#   SWEEP_N_ITER=100 ./ops/run_dds_buffer_sweep.sh
#   DDS_BASE=dds_catcma.yaml ./ops/run_dds_buffer_sweep.sh   # default dds_cma.yaml
#   FORCE=1 ./ops/run_dds_buffer_sweep.sh

DEFAULT_GPU_DEVICES=0,1,2,3,4,5,6,7
FIXED_BANDWIDTH="${FIXED_BANDWIDTH:-0.5}"
BUFFERS="${BUFFERS:-10000 30000 50000 100000}"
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

buf_tag() {  # 30000 -> 30k
  if [[ "$1" =~ ^[0-9]+000$ ]]; then echo "$(( $1 / 1000 ))k"; else echo "$1"; fi
}
BW_TAG="$(echo "$FIXED_BANDWIDTH" | tr '.' 'p')"

echo "DDS buffer sweep | base=${DDS_BASE} | dds_bandwidth=${FIXED_BANDWIDTH} | buffers=${BUFFERS}"
for buf in $BUFFERS; do
  run_name="${DDS_STEM}_bw${BW_TAG}_buf$(buf_tag "$buf")"
  config_path="${SWEEP_DIR}/${run_name}.yaml"
  {
    echo "extends: ../dds/${DDS_BASE}"
    echo "run_name: ${run_name}"
    echo "dds_bandwidth: ${FIXED_BANDWIDTH}"
    echo "dds_buffer_size: ${buf}"
    if [[ -n "$SWEEP_N_ITER" ]]; then echo "n_iterations: ${SWEEP_N_ITER}"; fi
  } > "$config_path"
  run_config "$config_path" "buf=${buf}"
done

qd_summary
