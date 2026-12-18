#!/usr/bin/env bash
# Three-way archive comparison at 1M scale (catCMA, 250 iterations):
#   proximity NS (nov)  |  elitist CVT NS (2imp, 1M cells)  |  DDS (1M buffer)
#
# Usage (from novelty_search/ on the server):
#   ./run_archive_compare.sh
#   FORCE=1 ./run_archive_compare.sh
#   MEM_LIMIT=128g ./run_archive_compare.sh   # recommended for 1M CVT/DDS RAM
#   N_ITER=250 ./run_archive_compare.sh       # override iteration count in YAMLs
#   NO_GPU=1 ./run_archive_compare.sh
#
# Safe to re-run: skips runs whose final archive already exists unless FORCE=1.

set -uo pipefail

IMAGE="${IMAGE:-eriknord_novelty}"
GPU_DEVICE="${GPU_DEVICE:-0}"
NO_GPU="${NO_GPU:-0}"
MEM_LIMIT="${MEM_LIMIT:-128g}"
CPUSET="${CPUSET:-0-32}"
FORCE="${FORCE:-0}"
N_ITER="${N_ITER:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ ! -f Dockerfile ]]; then
  echo "error: run this from the novelty_search/ directory (no Dockerfile found in $SCRIPT_DIR)." >&2
  exit 1
fi

COMPARE_DIR="configs/experiments/archive_compare"
mkdir -p "$COMPARE_DIR" data/pca data/embeddings data/centroids data/start-archives results

# Regenerate YAMLs so N_ITER override applies without hand-editing files.
write_yaml() {
  local path="$1"
  shift
  printf '%s\n' "$@" > "$path"
}

write_yaml "${COMPARE_DIR}/ns_catcma_nov.yaml" \
  "# Archive comparison: proximity NS + catCMA + NoveltyRanker." \
  "extends: ../ns_catcma_nov.yaml" \
  "n_iterations: ${N_ITER:-250}"

write_yaml "${COMPARE_DIR}/ns_cvt_catcma_2imp.yaml" \
  "# Archive comparison: elitist 1M-cell CVT NS + catCMA + TwoStageImprovementRanker." \
  "extends: ../base.yaml" \
  "mode: ns-cvt" \
  "operator: catcma" \
  "ranker: 2imp" \
  "cvt_cells: 1000000" \
  "n_iterations: ${N_ITER:-250}"

write_yaml "${COMPARE_DIR}/dds_catcma_1m.yaml" \
  "# Archive comparison: DDS + catCMA with 1M-measure KDE buffer." \
  "extends: ../dds_catcma.yaml" \
  "dds_buffer_size: 1000000" \
  "n_iterations: ${N_ITER:-250}"

CONFIGS=(
  "archive_compare/ns_catcma_nov.yaml:ns_catcma_nov:ns"
  "archive_compare/ns_cvt_catcma_2imp.yaml:ns-cvt_catcma_2imp:ns-cvt"
  "archive_compare/dds_catcma_1m.yaml:dds_catcma_density:dds"
)

GPU_ARGS=()
if [[ "$NO_GPU" != "1" ]]; then
  GPU_ARGS=(--gpus "\"device=${GPU_DEVICE}\"")
fi

FAILED=()
SKIPPED=()
RUN=()

echo "Archive compare | catCMA | n_iterations=${N_ITER:-250} | MEM_LIMIT=${MEM_LIMIT}"

for entry in "${CONFIGS[@]}"; do
  IFS=":" read -r config_file run_name mode <<< "$entry"
  config_path="configs/experiments/${config_file}"

  if [[ ! -f "$config_path" ]]; then
    echo "!! skipping ${config_file}: not found at ${config_path}" >&2
    FAILED+=("${config_file} (missing config)")
    continue
  fi

  final_archive="results/${run_name}/archive_${mode}_final.npz"
  if [[ "$FORCE" != "1" && -f "$final_archive" ]]; then
    echo "== ${config_file}: already finished (${final_archive}) — skipping. Set FORCE=1 to re-run."
    SKIPPED+=("$config_file")
    continue
  fi

  mkdir -p "results/${run_name}"
  log_file="results/${run_name}/docker_stdout.log"

  echo ""
  echo "=================================================================="
  echo "== Running ${config_file}  (run_name=${run_name})"
  echo "== Log: ${log_file}"
  echo "=================================================================="

  # shellcheck disable=SC2068
  docker run --rm --user "$(id -u):$(id -g)" -m="${MEM_LIMIT}" --init \
    ${GPU_ARGS[@]+"${GPU_ARGS[@]}"} \
    --cpuset-cpus="${CPUSET}" \
    -v "$(pwd)/configs:/workspace/configs" \
    -v "$(pwd)/data:/workspace/data" \
    -v "$(pwd)/results:/workspace/results" \
    "${IMAGE}" python3 qd_explore.py --config "${config_path}" \
    2>&1 | tee -a "${log_file}"
  status="${PIPESTATUS[0]}"

  if [[ "$status" -ne 0 ]]; then
    echo "!! ${config_file} exited with status ${status} — see ${log_file}" >&2
    FAILED+=("${config_file} (exit ${status})")
  else
    RUN+=("$config_file")
  fi
done

echo ""
echo "=================================================================="
echo "Done. ${#RUN[@]} run, ${#SKIPPED[@]} skipped, ${#FAILED[@]} failed."
if [[ ${#SKIPPED[@]} -gt 0 ]]; then
  printf 'Skipped (already finished): %s\n' "${SKIPPED[*]}"
fi
if [[ ${#FAILED[@]} -gt 0 ]]; then
  printf 'Failed: %s\n' "${FAILED[*]}"
  exit 1
fi

echo ""
echo "Compare metrics, e.g.:"
echo "  python3 compare_runs.py \\"
echo "    prox=results/ns_catcma_nov/metrics.csv \\"
echo "    cvt=results/ns-cvt_catcma_2imp/metrics.csv \\"
echo "    dds=results/dds_catcma_density/metrics.csv"
