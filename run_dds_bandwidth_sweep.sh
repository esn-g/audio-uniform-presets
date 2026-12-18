#!/usr/bin/env bash
# DDS bandwidth sweep: run dds_cma at several dds_bandwidth values (buffer fixed
# from base.yaml). Writes one experiment YAML per bandwidth under
# configs/experiments/dds_sweep/, then runs each through Docker sequentially.
#
# Compare results via metrics.csv: archive_size, n_new, mean_batch_density.
#
# Usage (from novelty_search/ on the server):
#   ./run_dds_bandwidth_sweep.sh
#   SWEEP_N_ITER=100 ./run_dds_bandwidth_sweep.sh   # short pilot (default: base.yaml n_iterations)
#   FORCE=1 ./run_dds_bandwidth_sweep.sh            # re-run finished sweeps
#   BANDWIDTHS="0.1 0.3 0.5" ./run_dds_bandwidth_sweep.sh
#   NO_GPU=1 ./run_dds_bandwidth_sweep.sh
#
# Safe to re-run: skips runs whose archive_dds_final.npz already exists unless FORCE=1.

set -uo pipefail

# ── Config (override via env vars) ────────────────────────────────────────────
IMAGE="${IMAGE:-eriknord_novelty}"
GPU_DEVICE="${GPU_DEVICE:-1}"
NO_GPU="${NO_GPU:-0}"
MEM_LIMIT="${MEM_LIMIT:-64g}"
CPUSET="${CPUSET:-0-32}"
FORCE="${FORCE:-0}"
# Space-separated bandwidths in PCA measure units (default: log-ish grid around 0.5).
BANDWIDTHS="${BANDWIDTHS:-0.15 0.25 0.5 1.0 2.0}"
# Optional: override n_iterations for all sweep runs (unset = inherit from base.yaml).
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
  # 0.15 -> 0p15, 2.0 -> 2p0
  echo "$1" | tr '.' 'p'
}

GPU_ARGS=()
if [[ "$NO_GPU" != "1" ]]; then
  GPU_ARGS=(--gpus "\"device=${GPU_DEVICE}\"")
fi

FAILED=()
SKIPPED=()
RUN=()

echo "DDS bandwidth sweep | base=${DDS_BASE} | bandwidths=${BANDWIDTHS}"
if [[ -n "$SWEEP_N_ITER" ]]; then
  echo "  n_iterations override: ${SWEEP_N_ITER}"
fi

for bw in $BANDWIDTHS; do
  tag="$(bw_tag "$bw")"
  run_name="${DDS_STEM}_bw${tag}"
  config_file="${SWEEP_DIR}/${DDS_STEM}_bw${tag}.yaml"
  config_rel="configs/experiments/dds_sweep/${DDS_STEM}_bw${tag}.yaml"

  {
    echo "extends: ../${DDS_BASE}"
    echo "dds_bandwidth: ${bw}"
    echo "run_name: ${run_name}"
    if [[ -n "$SWEEP_N_ITER" ]]; then
      echo "n_iterations: ${SWEEP_N_ITER}"
    fi
  } > "$config_file"

  final_archive="results/${run_name}/archive_dds_final.npz"
  if [[ "$FORCE" != "1" && -f "$final_archive" ]]; then
    echo "== bw=${bw}: already finished (${final_archive}) — skipping. Set FORCE=1 to re-run."
    SKIPPED+=("bw=${bw}")
    continue
  fi

  mkdir -p "results/${run_name}"
  log_file="results/${run_name}/docker_stdout.log"

  echo ""
  echo "=================================================================="
  echo "== dds_bandwidth=${bw}  (run_name=${run_name})"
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
    echo "!! bw=${bw} exited with status ${status} — see ${log_file}" >&2
    FAILED+=("bw=${bw} (exit ${status})")
  else
    RUN+=("bw=${bw}")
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
for bw in $BANDWIDTHS; do
  tag="$(bw_tag "$bw")"
  echo "    bw${tag}=results/${DDS_STEM}_bw${tag}/metrics.csv \\"
done
echo "    --out results/dds_bandwidth_sweep.png"
