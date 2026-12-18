#!/usr/bin/env bash
# Runs every ns_*/dds_* qd_explore.py experiment through Docker, sequentially,
# on a remote machine. Assumes:
#   * the image is already built (see rinstruction.txt: `docker build ...`)
#   * this script is run from the novelty_search/ directory (the one
#     containing Dockerfile, configs/, data/, results/)
#
# Experiment matrix (see configs/experiments/):
#   ns_{cma,catcma}_{nov,rd,2imp}   novelty search (2imp = zero objective)
#   ns_{random,uniform}              mutation / uniform baselines
#   dds_{cma,catcma}                 KDE density-descent search
#
# Usage:
#   ./run_all_ns_dds.sh                # run everything not already finished
#   FORCE=1 ./run_all_ns_dds.sh        # re-run even experiments with a final archive
#   NO_GPU=1 ./run_all_ns_dds.sh       # drop --gpus (CPU-only remote)
#   IMAGE=my_image GPU_DEVICE=1 ./run_all_ns_dds.sh
#
# Safe to re-run: experiments whose final archive already exists on disk are
# skipped unless FORCE=1, so an interrupted batch can just be restarted.

set -uo pipefail

# ── Config (override via env vars) ────────────────────────────────────────────
IMAGE="${IMAGE:-eriknord_novelty}"
GPU_DEVICE="${GPU_DEVICE:-0}"
NO_GPU="${NO_GPU:-0}"
MEM_LIMIT="${MEM_LIMIT:-64g}"
CPUSET="${CPUSET:-0-32}"
FORCE="${FORCE:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ ! -f Dockerfile ]]; then
  echo "error: run this from the novelty_search/ directory (no Dockerfile found in $SCRIPT_DIR)." >&2
  exit 1
fi

# "<config file>:<run_name>:<mode>" — run_name/mode mirror qd_explore.py's
# defaults (run_name: null -> "<mode>_<operator>_<ranker>"; see
# qdexplore/archives/modes.py DEFAULT_RANKERS for configs that leave `ranker` unset).
CONFIGS=(
  # NS + CMA-ES
  "ns_cma_nov.yaml:ns_cma_nov:ns"
  "ns_cma_rd.yaml:ns_cma_rd:ns"
  "ns_cma_2imp.yaml:ns_cma_2imp:ns"
  # NS + catCMA
  "ns_catcma_nov.yaml:ns_catcma_nov:ns"
  "ns_catcma_rd.yaml:ns_catcma_rd:ns"
  "ns_catcma_2imp.yaml:ns_catcma_2imp:ns"
  # NS baselines
  "ns_random.yaml:ns_random_nov:ns"
  "ns_uniform.yaml:ns_uniform_nov:ns"
  # DDS
  "dds_cma.yaml:dds_cma_density:dds"
  "dds_catcma.yaml:dds_catcma_density:dds"
)

echo "Preparing host directories (must exist + be user-owned before docker run)..."
mkdir -p data/pca data/embeddings data/centroids data/start-archives results

GPU_ARGS=()
if [[ "$NO_GPU" != "1" ]]; then
  GPU_ARGS=(--gpus "\"device=${GPU_DEVICE}\"")
fi

FAILED=()
SKIPPED=()
RUN=()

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
    echo "== ${config_file}: already finished (${final_archive} exists) — skipping. Set FORCE=1 to re-run."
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
