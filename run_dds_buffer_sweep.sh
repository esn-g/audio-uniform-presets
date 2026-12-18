#!/usr/bin/env bash
# DDS buffer-size sweep: run dds_cma at several dds_buffer_size values with a
# fixed dds_bandwidth (pick the winner from run_dds_bandwidth_sweep.sh).
# Writes one experiment YAML per buffer under configs/experiments/dds_sweep/,
# then runs each through Docker sequentially.
#
# Compare results via metrics.csv: archive_size, n_new, mean_batch_density.
#
# Usage (from novelty_search/ on the server):
#   ./run_dds_buffer_sweep.sh
#   FIXED_BANDWIDTH=0.25 ./run_dds_buffer_sweep.sh   # after bandwidth sweep
#   BUFFERS="5000 10000" ./run_dds_buffer_sweep.sh
#   SWEEP_N_ITER=100 ./run_dds_buffer_sweep.sh
#   FORCE=1 ./run_dds_buffer_sweep.sh
#   NO_GPU=1 ./run_dds_buffer_sweep.sh
#
# Safe to re-run: skips runs whose archive_dds_final.npz already exists unless FORCE=1.

set -uo pipefail

# ── Config (override via env vars) ────────────────────────────────────────────
IMAGE="${IMAGE:-eriknord_novelty}d"
GPU_DEVICE="${GPU_DEVICE:-1}"
NO_GPU="${NO_GPU:-0}"
MEM_LIMIT="${MEM_LIMIT:-64g}"
CPUSET="${CPUSET:-0-32}"
FORCE="${FORCE:-0}"
# Fixed bandwidth from the bandwidth sweep (PCA measure units).
FIXED_BANDWIDTH="${FIXED_BANDWIDTH:-0.5}"
# Space-separated KDE reservoir sizes (default: half / base / double of 10k).
BUFFERS="${BUFFERS:- 10000 30000 50000 100000}"
SWEEP_N_ITER="${SWEEP_N_ITER:-}"
DDS_BASE="${DDS_BASE:-dds_cma.yaml}"  # dds_cma.yaml | dds_catcma.yaml
DDS_STEM="${DDS_BASE%.yaml}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ ! -f Dockerfile ]]; then
  echo "error: run this from the novelty_search/ directory (no Dockerfile found in $SCRIPT_DIR)." >&2
  exit 1
fi

if [[ ! -f "configs/experiments/${DDS_BASE}" ]]; then
  echo "error: base experiment not found: configs/experiments/${DDS_BASE}" >&2
  exit 1
fi

SWEEP_DIR="configs/experiments/dds_sweep"
mkdir -p "$SWEEP_DIR" data/pca data/embeddings data/centroids data/start-archives results

bw_tag() {
  echo "$1" | tr '.' 'p'
}

buf_tag() {
  # 5000 -> 5k, 10000 -> 10k, 15000 -> 15k
  local b="$1"
  if [[ "$b" =~ ^[0-9]+000$ ]]; then
    echo "$(( b / 1000 ))k"
  else
    echo "$b"
  fi
}

BW_TAG="$(bw_tag "$FIXED_BANDWIDTH")"

GPU_ARGS=()
if [[ "$NO_GPU" != "1" ]]; then
  GPU_ARGS=(--gpus "\"device=${GPU_DEVICE}\"")
fi

FAILED=()
SKIPPED=()
RUN=()

echo "DDS buffer sweep | base=${DDS_BASE} | dds_bandwidth=${FIXED_BANDWIDTH} | buffers=${BUFFERS}"
if [[ -n "$SWEEP_N_ITER" ]]; then
  echo "  n_iterations override: ${SWEEP_N_ITER}"
fi

for buf in $BUFFERS; do
  btag="$(buf_tag "$buf")"
  run_name="${DDS_STEM}_bw${BW_TAG}_buf${btag}"
  config_file="${SWEEP_DIR}/${run_name}.yaml"
  config_rel="configs/experiments/dds_sweep/${run_name}.yaml"

  {
    echo "extends: ../${DDS_BASE}"
    echo "dds_bandwidth: ${FIXED_BANDWIDTH}"
    echo "dds_buffer_size: ${buf}"
    echo "run_name: ${run_name}"
    if [[ -n "$SWEEP_N_ITER" ]]; then
      echo "n_iterations: ${SWEEP_N_ITER}"
    fi
  } > "$config_file"

  final_archive="results/${run_name}/archive_dds_final.npz"
  if [[ "$FORCE" != "1" && -f "$final_archive" ]]; then
    echo "== buf=${buf}: already finished (${final_archive}) — skipping. Set FORCE=1 to re-run."
    SKIPPED+=("buf=${buf}")
    continue
  fi

  mkdir -p "results/${run_name}"
  log_file="results/${run_name}/docker_stdout.log"

  echo ""
  echo "=================================================================="
  echo "== dds_bandwidth=${FIXED_BANDWIDTH} dds_buffer_size=${buf}  (run_name=${run_name})"
  echo "== Config: ${config_rel}"
  echo "== Log: ${log_file}"
  echo "=================================================================="

  # shellcheck disable=SC2068
  docker run --rm --user "$(id -u):$(id -g)" -m="${MEM_LIMIT}" --init \
    ${GPU_ARGS[@]+"${GPU_ARGS[@]}"} \
    --cpuset-cpus="${CPUSET}" \
    -v "$(pwd)/configs:/workspace/configs" \
    -v "$(pwd)/data:/workspace/data" \
    -v "$(pwd)/results:/workspace/results" \
    "${IMAGE}" python3 qd_explore.py --config "${config_rel}" \
    2>&1 | tee -a "${log_file}"
  status="${PIPESTATUS[0]}"

  if [[ "$status" -ne 0 ]]; then
    echo "!! buf=${buf} exited with status ${status} — see ${log_file}" >&2
    FAILED+=("buf=${buf} (exit ${status})")
  else
    RUN+=("buf=${buf}")
  fi
done

echo ""
echo "=================================================================="
echo "Done. ${#RUN[@]} run, ${#SKIPPED[@]} skipped, ${#FAILED[@]} failed."
if [[ ${#SKIPPED[@]} -gt 0 ]]; then
  printf 'Skipped: %s\n' "${SKIPPED[*]}"
fi
if [[ ${#FAILED[@]} -gt 0 ]]; then
  printf 'Failed: %s\n' "${FAILED[*]}"
  exit 1
fi

echo ""
echo "Compare metrics, e.g.:"
echo "  python3 compare_runs.py \\"
for buf in $BUFFERS; do
  btag="$(buf_tag "$buf")"
  echo "    buf${btag}=results/${DDS_STEM}_bw${BW_TAG}_buf${btag}/metrics.csv \\"
done
echo "    --out results/dds_buffer_sweep_bw${BW_TAG}.png"
