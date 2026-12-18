# Shared helpers for ops/run_*.sh — source it, don't run it.
#
# Every run script: optionally set DEFAULT_GPU_DEVICES / MEM_LIMIT defaults,
# source this file, call `run_config <config.yaml>` per experiment, then
# end with `qd_summary` (its status is the script's exit status).
#
# Env overrides (all optional):
#   IMAGE=eriknord_novelty    Docker image (build: see ops/RUNBOOK.md)
#   GPU_DEVICES=0,1           host GPUs to expose (GPU_DEVICE=… also accepted)
#   NO_GPU=1                  no --gpus flag (CPU-only host)
#   MEM_LIMIT=64g  CPUSET=0-32
#   FORCE=1                   re-run experiments that already have a final archive
#
# The results folder is the config's `run_name:` (results/<run_name>/); a run is
# considered finished when results/<run_name>/archive_*_final.npz exists.

set -uo pipefail

IMAGE="${IMAGE:-eriknord_novelty}"
NO_GPU="${NO_GPU:-0}"
MEM_LIMIT="${MEM_LIMIT:-64g}"
CPUSET="${CPUSET:-0-32}"
FORCE="${FORCE:-0}"
GPU_DEVICES="${GPU_DEVICES:-${GPU_DEVICE:-${DEFAULT_GPU_DEVICES:-0}}}"

EXP_DIR="configs/experiments"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
if [[ ! -f Dockerfile ]]; then
  echo "error: expected the novelty_search/ repo root at ${REPO_ROOT} (no Dockerfile)." >&2
  exit 1
fi

# Must exist + be user-owned before `docker run --user` writes into them.
mkdir -p data/pca data/embeddings data/centroids data/start-archives results

GPU_ARGS=()
if [[ "$NO_GPU" != "1" ]]; then
  GPU_ARGS=(--gpus "\"device=${GPU_DEVICES}\"")
fi

RUN=()
SKIPPED=()
FAILED=()

# Print the top-level `run_name:` of a YAML (quotes and trailing comments stripped).
config_run_name() {
  sed -n -E "s/^run_name:[[:space:]]*[\"']?([^\"'#[:space:]]+).*/\1/p" "$1" | head -n 1
}

# run_config <config path relative to repo root> [label]
run_config() {
  local config_path="$1"
  local label="${2:-$1}"
  if [[ ! -f "$config_path" ]]; then
    echo "!! skipping ${label}: not found at ${config_path}" >&2
    FAILED+=("${label} (missing config)")
    return
  fi
  local run_name
  run_name="$(config_run_name "$config_path")"
  if [[ -z "$run_name" ]]; then
    echo "!! skipping ${label}: no top-level run_name: in ${config_path}" >&2
    FAILED+=("${label} (no run_name)")
    return
  fi

  local finals=(results/"${run_name}"/archive_*_final.npz)
  if [[ "$FORCE" != "1" && -f "${finals[0]}" ]]; then
    echo "== ${label}: already finished (${finals[0]}) — skipping. Set FORCE=1 to re-run."
    SKIPPED+=("$label")
    return
  fi

  mkdir -p "results/${run_name}"
  local log_file="results/${run_name}/docker_stdout.log"
  echo ""
  echo "=================================================================="
  echo "== Running ${label}  (run_name=${run_name})"
  echo "== Config: ${config_path}"
  echo "== Log: ${log_file}"
  echo "=================================================================="

  docker run --rm --user "$(id -u):$(id -g)" -m="${MEM_LIMIT}" --init \
    ${GPU_ARGS[@]+"${GPU_ARGS[@]}"} \
    --cpuset-cpus="${CPUSET}" \
    -v "$(pwd)/configs:/workspace/configs" \
    -v "$(pwd)/data:/workspace/data" \
    -v "$(pwd)/results:/workspace/results" \
    "${IMAGE}" python3 qd_explore.py --config "${config_path}" \
    2>&1 | tee -a "${log_file}"
  local status="${PIPESTATUS[0]}"

  if [[ "$status" -ne 0 ]]; then
    echo "!! ${label} exited with status ${status} — see ${log_file}" >&2
    FAILED+=("${label} (exit ${status})")
  else
    RUN+=("$label")
  fi
}

# Final tally; returns 1 if anything failed.
qd_summary() {
  echo ""
  echo "=================================================================="
  echo "Done. ${#RUN[@]} run, ${#SKIPPED[@]} skipped, ${#FAILED[@]} failed."
  if [[ ${#SKIPPED[@]} -gt 0 ]]; then
    printf 'Skipped (already finished): %s\n' "${SKIPPED[*]}"
  fi
  if [[ ${#FAILED[@]} -gt 0 ]]; then
    printf 'Failed: %s\n' "${FAILED[*]}"
    return 1
  fi
}
