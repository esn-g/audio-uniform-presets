#!/usr/bin/env bash
# Three-way archive comparison at 1M scale (catCMA, 250 iterations):
#   proximity NS (nov)  |  elitist CVT NS (2imp, 1M cells)  |  DDS (1M buffer)
# (Re)writes the three YAMLs under configs/experiments/archive_compare/.
#
# Usage:
#   ./ops/run_archive_compare.sh
#   FORCE=1 ./ops/run_archive_compare.sh
#   N_ITER=100 ./ops/run_archive_compare.sh   # override iteration count
#   MEM_LIMIT=256g ./ops/run_archive_compare.sh   # default 128g (1M CVT/DDS RAM)
#
# NOTE: run names are shared with the main experiments (ns_catcma_nov,
# dds_catcma_density), so finished main runs are skipped here and vice versa.

DEFAULT_GPU_DEVICES=0,1,2,3,4,5,6,7
MEM_LIMIT="${MEM_LIMIT:-128g}"
N_ITER="${N_ITER:-250}"
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

COMPARE_DIR="${EXP_DIR}/archive_compare"
mkdir -p "$COMPARE_DIR"

printf '%s\n' \
  "# Archive comparison: proximity NS + catCMA + NoveltyRanker." \
  "extends: ../ns/ns_catcma_nov.yaml" \
  "run_name: ns_catcma_nov" \
  "n_iterations: ${N_ITER}" > "${COMPARE_DIR}/ns_catcma_nov.yaml"
printf '%s\n' \
  "# Archive comparison: elitist 1M-cell CVT NS + catCMA + TwoStageImprovementRanker." \
  "# Diversity-only (zero objective); nov ranker is incompatible with CVTArchive." \
  "extends: ../../base.yaml" \
  "run_name: ns-cvt_catcma_2imp" \
  "mode: ns-cvt" \
  "operator: catcma" \
  "ranker: 2imp" \
  "cvt_cells: 1000000" \
  "n_iterations: ${N_ITER}" > "${COMPARE_DIR}/ns_cvt_catcma_2imp.yaml"
printf '%s\n' \
  "# Archive comparison: DDS + catCMA with 1M-measure KDE buffer." \
  "extends: ../dds/dds_catcma.yaml" \
  "run_name: dds_catcma_density" \
  "dds_buffer_size: 1000000" \
  "n_iterations: ${N_ITER}" > "${COMPARE_DIR}/dds_catcma_1m.yaml"

echo "Archive compare | catCMA | n_iterations=${N_ITER} | MEM_LIMIT=${MEM_LIMIT}"
for cfg in ns_catcma_nov ns_cvt_catcma_2imp dds_catcma_1m; do
  run_config "${COMPARE_DIR}/${cfg}.yaml" "archive_compare/${cfg}"
done

qd_summary
