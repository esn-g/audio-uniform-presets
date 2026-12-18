#!/usr/bin/env bash
# Runs every quality-objective qd_explore.py experiment (nslc_* + cmamae_*)
# through Docker, sequentially, on a remote machine. Assumes:
#   * the image is already built (see rinstruction.txt: `docker build ...`)
#     — NOTE: the torchcrepe+pyloudnorm quality objective needs an image built
#     from the current requirements.txt (rebuild if your image predates it)
#   * this script is run from the novelty_search/ directory (the one
#     containing Dockerfile, configs/, data/, results/)
#
# Usage:
#   ./run_all_quality.sh                # run everything not already finished
#   FORCE=1 ./run_all_quality.sh        # re-run even experiments with a final archive
#   NO_GPU=1 ./run_all_quality.sh       # drop --gpus (CPU-only remote)
#   IMAGE=my_image GPU_DEVICES=3,4,5 ./run_all_quality.sh
#
# GPU_DEVICES lists the host GPUs to expose (default 0,1,2). Inside the
# container they renumber to cuda:0..k-1: CLAP runs on cuda:0 and the
# torchcrepe pitch pool (quality.crepe_devices: auto) takes the rest — so
# expose >=2 GPUs to get pitch off the CLAP GPU.
#
# Safe to re-run: experiments whose final archive already exists on disk are
# skipped unless FORCE=1, so an interrupted batch can just be restarted.

set -uo pipefail

# ── Config (override via env vars) ────────────────────────────────────────────
IMAGE="${IMAGE:-eriknord_novelty}"
GPU_DEVICES="${GPU_DEVICES:-0,1,2,3,4,5,6,7}"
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
# defaults (run_name: null -> "<mode>_<operator>_<ranker>"). All of these use
# the pitch*loudness quality objective (mode nslc or cma-mae).
CONFIGS=(
  "nslc_cma_2imp.yaml:nslc_cma_2imp:nslc"
  "nslc_cma_2rd.yaml:nslc_cma_2rd:nslc"
  "nslc_catcma_2imp.yaml:nslc_catcma_2imp:nslc"
  "nslc_catcma_2rd.yaml:nslc_catcma_2rd:nslc"
  "nslc_random.yaml:nslc_random_nslc:nslc"
  "cmamae_cma.yaml:cma-mae_cma_imp:cma-mae"
  "cmamae_catcma.yaml:cma-mae_catcma_imp:cma-mae"
)

echo "Preparing host directories (must exist + be user-owned before docker run)..."
mkdir -p data/pca data/embeddings data/centroids data/start-archives results

GPU_ARGS=()
if [[ "$NO_GPU" != "1" ]]; then
  GPU_ARGS=(--gpus "\"device=${GPU_DEVICES}\"")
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
