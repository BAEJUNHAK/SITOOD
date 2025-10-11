#!/bin/bash

###############################################################################
# Fair Comparison Runner
# sit_diffpath_v2 vs diffpath-1 공정한 비교 실험 자동화 스크립트
###############################################################################

set -e  # 에러 발생 시 중단

# ============================================================================
# 설정 (사용자 환경에 맞게 수정)
# ============================================================================

# 데이터 경로
DATA_ROOT="/content/drive/MyDrive/PIL개인연구/data"
CIFAR10_TRAIN="${DATA_ROOT}/cifar10/train"
CIFAR10_TEST="${DATA_ROOT}/cifar10/test"
CIFAR100_TEST="${DATA_ROOT}/cifar100/test"
SVHN_TEST="${DATA_ROOT}/svhn/test"

# 모델 경로 (공정한 비교를 위해 ImageNet 모델 사용!)
DIFFPATH_MODEL="imagenet"  # celeba 대신 imagenet 사용
DIFFPATH_MODEL_PATH="./diffpath-1/imagenet64_uncond_100M_1500K.pt"  # ImageNet 64x64 모델
DIFFPATH_CONFIG="configs/imagenet_model_config.yaml"
SIT_MODEL_PATH="./runs/sit_diffpath_v2_with_divergence_cifar10/sit_diffpath_v2_model.pkl"

# 실험 설정 (현재 sit_v2 설정과 매칭)
BATCH_SIZE=16
N_STEPS=15
MAX_SAMPLES=2000

# 출력 디렉토리
OUTPUT_ROOT="./runs/fair_comparison"
mkdir -p ${OUTPUT_ROOT}

# ============================================================================
# 함수 정의
# ============================================================================

log() {
    echo ""
    echo "================================================================================"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1"
    echo "================================================================================"
    echo ""
}

check_file() {
    if [ ! -f "$1" ]; then
        echo "❌ Error: File not found: $1"
        exit 1
    fi
}

# ============================================================================
# Scenario 1: Baseline Comparison (Phase 1 only)
# ============================================================================

run_scenario_1() {
    log "Starting Scenario 1: Baseline Comparison"

    # ========================================
    # sit_diffpath_v2 (Phase 1 only)
    # ========================================
    log "Running sit_diffpath_v2 (Phase 1 only)..."

    python SITOOD/sit_diffpath_v2/scripts/train_sit_diffpath_v2.py \
        --id_data_dir "${CIFAR10_TRAIN}" \
        --output_dir "${OUTPUT_ROOT}/scenario1/sit_v2_baseline" \
        --batch_size ${BATCH_SIZE} \
        --n_steps ${N_STEPS} \
        --use_geometric False \
        --use_divergence False \
        --max_samples ${MAX_SAMPLES}

    python SITOOD/sit_diffpath_v2/scripts/evaluate_sit_diffpath_v2.py \
        --model_path "${OUTPUT_ROOT}/scenario1/sit_v2_baseline/sit_diffpath_v2_model.pkl" \
        --id_data_dir "${CIFAR10_TEST}" \
        --ood_data_dirs "${CIFAR100_TEST}" \
        --sampling_strategy equal \
        --output_dir "${OUTPUT_ROOT}/scenario1/sit_v2_results_cifar100" \
        --batch_size ${BATCH_SIZE} \
        --max_samples ${MAX_SAMPLES}

    # ========================================
    # diffpath-1
    # ========================================
    log "Running diffpath-1..."

    cd diffpath-1

    # Train statistics
    python save_train_statistics.py \
        --model ${DIFFPATH_MODEL} \
        --data_dir "${CIFAR10_TRAIN}" \
        --dataset cifar10 \
        --model_path "${DIFFPATH_MODEL_PATH}" \
        --config ${DIFFPATH_CONFIG} \
        --batch_size ${BATCH_SIZE} \
        --n_ddim_steps ${N_STEPS} \
        --device 0 \
        --max_samples ${MAX_SAMPLES}

    # Test statistics (ID)
    python save_test_statistics.py \
        --model ${DIFFPATH_MODEL} \
        --data_dir "${CIFAR10_TEST}" \
        --dataset cifar10 \
        --model_path "${DIFFPATH_MODEL_PATH}" \
        --config ${DIFFPATH_CONFIG} \
        --batch_size ${BATCH_SIZE} \
        --n_ddim_steps ${N_STEPS} \
        --device 0 \
        --max_samples ${MAX_SAMPLES}

    # Test statistics (OOD - CIFAR100)
    python save_test_statistics.py \
        --model ${DIFFPATH_MODEL} \
        --data_dir "${CIFAR100_TEST}" \
        --dataset cifar100 \
        --model_path "${DIFFPATH_MODEL_PATH}" \
        --config ${DIFFPATH_CONFIG} \
        --batch_size ${BATCH_SIZE} \
        --n_ddim_steps ${N_STEPS} \
        --device 0 \
        --max_samples ${MAX_SAMPLES}

    # Evaluation
    python eval_6d.py \
        --model ${DIFFPATH_MODEL} \
        --in_dist cifar10 \
        --out_of_dist cifar100 \
        --n_ddim_steps ${N_STEPS} \
        > "../${OUTPUT_ROOT}/scenario1/diffpath1_results_cifar100.txt"

    cd ..

    log "Scenario 1 completed!"
}

# ============================================================================
# Scenario 2: Full Capability Comparison
# ============================================================================

run_scenario_2() {
    log "Starting Scenario 2: Full Capability Comparison"

    # ========================================
    # sit_diffpath_v2 (기존 실험 결과 사용)
    # ========================================
    log "Using existing sit_diffpath_v2 results (Phase 1+2+Divergence)..."

    check_file "${SIT_MODEL_PATH}"

    python SITOOD/sit_diffpath_v2/scripts/evaluate_sit_diffpath_v2.py \
        --model_path "${SIT_MODEL_PATH}" \
        --id_data_dir "${CIFAR10_TEST}" \
        --ood_data_dirs "${CIFAR100_TEST}" \
        --sampling_strategy equal \
        --output_dir "${OUTPUT_ROOT}/scenario2/sit_v2_results_cifar100" \
        --batch_size ${BATCH_SIZE} \
        --max_samples ${MAX_SAMPLES}

    # ========================================
    # diffpath-1 (Scenario 1과 동일, 이미 실행됨)
    # ========================================
    log "Using diffpath-1 results from Scenario 1..."

    log "Scenario 2 completed!"
}

# ============================================================================
# Scenario 3: Multi-OOD Evaluation
# ============================================================================

run_scenario_3() {
    log "Starting Scenario 3: Multi-OOD Evaluation"

    # ========================================
    # sit_diffpath_v2 - Multiple OOD datasets
    # ========================================
    log "Evaluating sit_diffpath_v2 on multiple OOD datasets..."

    # SVHN
    python SITOOD/sit_diffpath_v2/scripts/evaluate_sit_diffpath_v2.py \
        --model_path "${SIT_MODEL_PATH}" \
        --id_data_dir "${CIFAR10_TEST}" \
        --ood_data_dirs "${SVHN_TEST}" \
        --sampling_strategy equal \
        --output_dir "${OUTPUT_ROOT}/scenario3/sit_v2_results_svhn" \
        --batch_size ${BATCH_SIZE} \
        --max_samples ${MAX_SAMPLES}

    # ========================================
    # diffpath-1 - Multiple OOD datasets
    # ========================================
    log "Evaluating diffpath-1 on multiple OOD datasets..."

    cd diffpath-1

    # SVHN
    python save_test_statistics.py \
        --model ${DIFFPATH_MODEL} \
        --data_dir "${SVHN_TEST}" \
        --dataset svhn \
        --model_path "${DIFFPATH_MODEL_PATH}" \
        --config ${DIFFPATH_CONFIG} \
        --batch_size ${BATCH_SIZE} \
        --n_ddim_steps ${N_STEPS} \
        --device 0 \
        --max_samples ${MAX_SAMPLES}

    python eval_6d.py \
        --model ${DIFFPATH_MODEL} \
        --in_dist cifar10 \
        --out_of_dist svhn \
        --n_ddim_steps ${N_STEPS} \
        > "../${OUTPUT_ROOT}/scenario3/diffpath1_results_svhn.txt"

    cd ..

    log "Scenario 3 completed!"
}

# ============================================================================
# 결과 비교 및 시각화
# ============================================================================

compare_results() {
    log "Comparing results..."

    python scripts/compare_methods.py \
        --scenario1_dir "${OUTPUT_ROOT}/scenario1" \
        --scenario2_dir "${OUTPUT_ROOT}/scenario2" \
        --scenario3_dir "${OUTPUT_ROOT}/scenario3" \
        --output_file "${OUTPUT_ROOT}/comparison_report.md"

    log "Comparison report saved to: ${OUTPUT_ROOT}/comparison_report.md"
}

# ============================================================================
# 메인 실행
# ============================================================================

main() {
    log "Fair Comparison Experiment Started"

    # 환경 체크
    log "Checking environment..."
    check_file "${DIFFPATH_MODEL_PATH}"

    # 시나리오 선택
    if [ "$1" == "1" ] || [ "$1" == "all" ]; then
        run_scenario_1
    fi

    if [ "$1" == "2" ] || [ "$1" == "all" ]; then
        run_scenario_2
    fi

    if [ "$1" == "3" ] || [ "$1" == "all" ]; then
        run_scenario_3
    fi

    # 결과 비교
    if [ "$1" == "all" ] || [ "$1" == "compare" ]; then
        compare_results
    fi

    log "All experiments completed successfully! 🎉"
    echo ""
    echo "Results saved in: ${OUTPUT_ROOT}"
    echo ""
}

# ============================================================================
# Usage
# ============================================================================

if [ $# -eq 0 ]; then
    echo "Usage: $0 [1|2|3|all|compare]"
    echo ""
    echo "  1       : Run Scenario 1 (Baseline Comparison)"
    echo "  2       : Run Scenario 2 (Full Capability)"
    echo "  3       : Run Scenario 3 (Multi-OOD)"
    echo "  all     : Run all scenarios"
    echo "  compare : Compare results only"
    echo ""
    exit 1
fi

main "$1"
