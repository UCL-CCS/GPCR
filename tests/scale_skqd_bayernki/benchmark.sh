#!/bin/bash
# =============================================================================
#  SKQD Benchmark Suite
#
#  Usage:
#    ./benchmark.sh submit   Submit all benchmark jobs (50 total)
#    ./benchmark.sh run      Run benchmark directly (called by SLURM)
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPUS_PER_NODE=4

# ---- Shared SLURM settings ----
SLURM_ACCOUNT="di35hef"
SLURM_PARTITION="lrz-hgx-h100-94x4"

# =============================================================================
#  SLURM Submission
# =============================================================================

submit_single_job() {
    local ngpu="$1"
    local nconfigs="$2"
    local molecule="$3"
    local mol_label="$4"
    local output_csv="$5"

    local nnodes=$(( (ngpu + GPUS_PER_NODE - 1) / GPUS_PER_NODE ))
    local tasks_per_node=$(( ngpu < GPUS_PER_NODE ? ngpu : GPUS_PER_NODE ))
    local configs_m=$((nconfigs / 1000000))
    local walltime="16:00:00"
    local label="${mol_label}-${configs_m}M-${ngpu}gpu"

    echo "Submitting: ${label} (${nnodes} node(s), ${tasks_per_node} tasks/node)"

    sbatch \
        -p "$SLURM_PARTITION" \
        -t "$walltime" \
        -N "$nnodes" \
        --reservation="120GPU" \
        --qos="bigone" \
        --gres=gpu:"$tasks_per_node" \
        --ntasks-per-node="$tasks_per_node" \
        -J "skqd-${label}" \
        -o "${SCRIPT_DIR}/logs/${label}-%j.out" \
        -e "${SCRIPT_DIR}/logs/${label}-%j.err" \
        --export=ALL,BENCH_GPU_COUNT="$ngpu",BENCH_SCRIPT_DIR="$SCRIPT_DIR",BENCH_CONFIGS_LIST="$nconfigs",BENCH_MOLECULES="$molecule",BENCH_MOL_LABELS="$mol_label",BENCH_OUTPUT_CSV="$output_csv" \
        "${SCRIPT_DIR}/benchmark.sh" run
}

do_submit() {
    echo "============================================================"
    echo "  Submitting SKQD scale-up benchmark"
    echo "  Molecules: TS_ROHF_AVAS_26, N2_cc-pvdz"
    echo "  Configs:   20M 40M 60M 80M 100M"
    echo "  GPUs:      64"
    echo "============================================================"
    echo ""

    local molecules=("datasets/TS_ROHF_AVAS_26.json" "datasets/N2_basis=cc-pvdz_r=1.0.json")
    local mol_labels=("TS_ROHF_AVAS_26" "N2_cc-pvdz")
    local configs=(20000000 40000000 60000000 80000000 100000000)
    local gpus=(64)
    local output_csv="scaleup_results.csv"

    mkdir -p "${SCRIPT_DIR}/logs"

    local count=0
    for m_idx in "${!molecules[@]}"; do
        for nconfigs in "${configs[@]}"; do
            for ngpu in "${gpus[@]}"; do
                submit_single_job "$ngpu" "$nconfigs" \
                    "${molecules[$m_idx]}" "${mol_labels[$m_idx]}" "$output_csv"
                count=$((count + 1))
            done
        done
    done

    echo ""
    echo "============================================================"
    echo "  Submitted $count jobs total."
    echo "  Monitor with: squeue -u \$USER"
    echo "============================================================"
}

# =============================================================================
#  Benchmark Execution (called by SLURM)
# =============================================================================

do_run() {
    SCRIPT_DIR="${BENCH_SCRIPT_DIR:-$SCRIPT_DIR}"

    # ---- Container configuration ----
    CONT="$HOME/nvidia+pytorch+24.12-py3.sqsh"
    MOUNTS="${SCRIPT_DIR}:${SCRIPT_DIR}"

    # ---- Configuration ----
    SCRIPT="skqd_scaleup.py"
    read -ra MOLECULES <<< "${BENCH_MOLECULES}"
    read -ra MOL_LABELS <<< "${BENCH_MOL_LABELS}"
    GPU_COUNTS=(${BENCH_GPU_COUNT})
    read -ra N_CONFIGS_LIST <<< "${BENCH_CONFIGS_LIST}"

    OUTPUT_CSV="${BENCH_OUTPUT_CSV:-scaleup_results.csv}"

    RUN_TIMESTAMP=$(date '+%Y%m%d_%H%M%S')
    BASE_RESULTS="${SCRIPT_DIR}/results_${RUN_TIMESTAMP}"
    LOGS_DIR="${BASE_RESULTS}/logs"
    mkdir -p "$LOGS_DIR"

    CSV_HEADER="molecule,n_gpus,n_configs,total_time_s,setup_time_s,total_matvec_s,total_compute_s,total_comm_s,lanczos_other_s,avg_matvec_ms,avg_compute_ms,avg_comm_ms,matvec_calls,gpu_mem_setup_mb,gpu_mem_peak_mb,ritz_calls,ritz_time_s,gpu2cpu_transfers,gpu2cpu_bytes,cpu2gpu_transfers,cpu2gpu_bytes,eigenvalue,n_restarts,iter_count,final_residual,matvec_min_ms,matvec_max_ms,matvec_stddev_ms,effective_gflops,effective_bw_gbs,hash_build_time_s,comm_fraction_pct,device_peak_mem_mb,host_peak_rss_mb,total_wall_time_s,lanczos_vec_mem_mb,rel_error,error_mha"

    MASTER_CSV="${BASE_RESULTS}/all_results.csv"
    echo "$CSV_HEADER" > "$MASTER_CSV"

    echo "============================================================"
    echo "  SKQD Benchmark Suite"
    echo "============================================================"
    echo "  Script:      $SCRIPT"
    echo "  Molecules:   ${MOL_LABELS[*]}"
    echo "  n_configs:   ${N_CONFIGS_LIST[*]}"
    echo "  GPU counts:  ${GPU_COUNTS[*]}"
    echo "  Results:     $MASTER_CSV"
    echo "  Logs:        $LOGS_DIR/"
    echo "============================================================"
    echo ""

    RUN_COUNT=0
    TOTAL_RUNS=$(( ${#MOLECULES[@]} * ${#N_CONFIGS_LIST[@]} * ${#GPU_COUNTS[@]} ))

    for m_idx in "${!MOLECULES[@]}"; do
        MOLECULE="${MOLECULES[$m_idx]}"
        MOL_LABEL="${MOL_LABELS[$m_idx]}"

        for N_CONFIGS in "${N_CONFIGS_LIST[@]}"; do

            echo ""
            echo "############################################################"
            echo "  Molecule: $MOLECULE ($MOL_LABEL)"
            echo "  n_configs: $N_CONFIGS"
            echo "############################################################"

            for NGPU in "${GPU_COUNTS[@]}"; do
                RUN_COUNT=$((RUN_COUNT + 1))
                echo ""
                echo "------------------------------------------------------------"
                echo "  [$RUN_COUNT/$TOTAL_RUNS] $MOL_LABEL / n_configs=$N_CONFIGS / ${NGPU} GPU(s)"
                echo "------------------------------------------------------------"

                OUTFILE="${LOGS_DIR}/${MOL_LABEL}_${N_CONFIGS}_${NGPU}gpu.txt"
                MOL_PATH="${SCRIPT_DIR}/${MOLECULE}"

                CUPY_CACHE_DIR=${SCRIPT_DIR}/cupy_cache srun --ntasks="$NGPU" --mpi=pmi2 \
                    --container-image="${CONT}" \
                    --container-mounts="${MOUNTS}" \
                    --container-workdir="${SCRIPT_DIR}" \
                    bash -c "pip install -q mpi4py cupy-cuda12x 2>/dev/null; python '${SCRIPT_DIR}/${SCRIPT}' --molecule '${MOL_PATH}' --n_configs ${N_CONFIGS} --tile_size 32 --output_csv '${OUTPUT_CSV}'" \
                    2>&1 | tee "$OUTFILE"

                TOTAL_TIME=$(grep "Total eigsh time:" "$OUTFILE" | awk '{print $4}' || true)
                SETUP_TIME=$(grep "Setup time:" "$OUTFILE" | tail -1 | awk '{print $3}' || true)
                TOTAL_MATVEC=$(grep "Total matvec:" "$OUTFILE" | awk '{print $3}' || true)
                TOTAL_COMPUTE=$(grep "Total compute:" "$OUTFILE" | awk '{print $3}' || true)
                TOTAL_COMM=$(grep "Total comm:" "$OUTFILE" | awk '{print $3}' || true)
                LANCZOS_OTHER=$(grep "Lanczos other:" "$OUTFILE" | awk '{print $3}' || true)
                AVG_MATVEC=$(grep "Avg matvec time:" "$OUTFILE" | awk '{print $4}' || true)
                AVG_COMPUTE=$(grep "Compute:" "$OUTFILE" | head -1 | awk '{print $2}' || true)
                AVG_COMM=$(grep "Communication:" "$OUTFILE" | head -1 | awk '{print $2}' || true)
                MATVEC_CALLS=$(grep "Matvec calls:" "$OUTFILE" | awk '{print $3}' || true)
                EIGENVALUE=$(grep "Eigenvalue:" "$OUTFILE" | head -1 | awk '{print $2}' || true)

                GPU_MEM_SETUP=$(grep "GPU mem after setup:" "$OUTFILE" | awk '{print $5}' || true)
                GPU_MEM_PEAK=$(grep "GPU mem peak:" "$OUTFILE" | awk '{print $4}' || true)
                RITZ_CALLS=$(grep "Ritz solve calls:" "$OUTFILE" | awk '{print $4}' || true)
                RITZ_TIME=$(grep "Ritz solve time:" "$OUTFILE" | awk '{print $4}' || true)
                GPU2CPU_TRANSFERS=$(grep "GPU->CPU transfers:" "$OUTFILE" | awk '{print $3}' || true)
                GPU2CPU_BYTES=$(grep "GPU->CPU bytes:" "$OUTFILE" | awk '{print $3}' || true)
                CPU2GPU_TRANSFERS=$(grep "CPU->GPU transfers:" "$OUTFILE" | awk '{print $3}' || true)
                CPU2GPU_BYTES=$(grep "CPU->GPU bytes:" "$OUTFILE" | awk '{print $3}' || true)

                N_RESTARTS=$(grep "Thick restarts:" "$OUTFILE" | awk '{print $3}' || true)
                ITER_COUNT=$(grep "Lanczos iters:" "$OUTFILE" | awk '{print $3}' || true)
                FINAL_RESIDUAL=$(grep "Final residual:" "$OUTFILE" | awk '{print $3}' || true)
                MATVEC_MIN=$(grep "Min matvec:" "$OUTFILE" | awk '{print $3}' || true)
                MATVEC_MAX=$(grep "Max matvec:" "$OUTFILE" | awk '{print $3}' || true)
                MATVEC_STDDEV=$(grep "Stddev matvec:" "$OUTFILE" | awk '{print $3}' || true)
                EFFECTIVE_GFLOPS=$(grep "Effective GFLOPS:" "$OUTFILE" | awk '{print $3}' || true)
                EFFECTIVE_BW=$(grep "Effective BW GBs:" "$OUTFILE" | awk '{print $4}' || true)
                HASH_BUILD_TIME=$(grep "Hash build time:" "$OUTFILE" | awk '{print $4}' || true)
                COMM_FRAC=$(grep "Comm fraction:" "$OUTFILE" | awk '{gsub(/%/,""); print $3}' || true)
                DEVICE_PEAK_MEM=$(grep "Dev mem peak:" "$OUTFILE" | awk '{print $4}' || true)
                HOST_PEAK_RSS=$(grep "Host peak RSS:" "$OUTFILE" | awk '{print $4}' || true)
                TOTAL_WALL_TIME=$(grep "Total wall time:" "$OUTFILE" | awk '{print $4}' || true)
                LANCZOS_VEC_MEM=$(grep "Lanczos vec mem:" "$OUTFILE" | awk '{print $4}' || true)
                REL_ERROR=$(grep "Rel error:" "$OUTFILE" | awk '{print $3}' || true)
                ERROR_MHA=$(grep "Error mHa:" "$OUTFILE" | awk '{print $3}' || true)

                ROW="$MOL_LABEL,$NGPU,$N_CONFIGS,$TOTAL_TIME,$SETUP_TIME,$TOTAL_MATVEC,$TOTAL_COMPUTE,$TOTAL_COMM,$LANCZOS_OTHER,$AVG_MATVEC,$AVG_COMPUTE,$AVG_COMM,$MATVEC_CALLS,$GPU_MEM_SETUP,$GPU_MEM_PEAK,$RITZ_CALLS,$RITZ_TIME,$GPU2CPU_TRANSFERS,$GPU2CPU_BYTES,$CPU2GPU_TRANSFERS,$CPU2GPU_BYTES,$EIGENVALUE,$N_RESTARTS,$ITER_COUNT,$FINAL_RESIDUAL,$MATVEC_MIN,$MATVEC_MAX,$MATVEC_STDDEV,$EFFECTIVE_GFLOPS,$EFFECTIVE_BW,$HASH_BUILD_TIME,$COMM_FRAC,$DEVICE_PEAK_MEM,$HOST_PEAK_RSS,$TOTAL_WALL_TIME,$LANCZOS_VEC_MEM,$REL_ERROR,$ERROR_MHA"

                echo "$ROW" >> "$MASTER_CSV"

                echo ""
                echo "  => Total time: ${TOTAL_TIME} s  |  Eigenvalue: ${EIGENVALUE}  |  Mem: ${GPU_MEM_PEAK} MB"
                echo ""
            done
        done
    done

    echo ""
    echo "============================================================"
    echo "  All $TOTAL_RUNS benchmarks complete!"
    echo "  Results: $MASTER_CSV"
    echo "  Logs:    $LOGS_DIR/"
    echo "============================================================"
    echo ""
    echo "Done!"
}

# =============================================================================
#  Main Dispatcher
# =============================================================================

case "${1:-run}" in
    submit)
        do_submit
        ;;
    run)
        do_run
        ;;
    *)
        echo "Usage: $0 {submit|run}"
        echo ""
        echo "  submit   Submit all benchmark jobs to SLURM"
        echo "  run      Run benchmark (called by SLURM)"
        exit 1
        ;;
esac
