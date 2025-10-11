"""
평가 및 메트릭 유틸리티
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 서버 환경 호환성
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from typing import Tuple, Dict, List, Optional
import os


def compute_ood_metrics(
    id_scores: np.ndarray,
    ood_scores: np.ndarray
) -> Dict[str, float]:
    """
    OOD 탐지 성능 메트릭 계산

    Args:
        id_scores: ID 데이터 점수들
        ood_scores: OOD 데이터 점수들

    Returns:
        Dict: 성능 메트릭들
    """
    # 레이블 생성 (ID=0, OOD=1)
    y_true = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    y_score = np.concatenate([id_scores, ood_scores])

    # AUROC
    auroc = roc_auc_score(y_true, y_score)

    # AUPR-Out (Average Precision for OOD detection)
    aupr_out = average_precision_score(y_true, y_score)

    # AUPR-In (Average Precision for ID detection)
    aupr_in = average_precision_score(1 - y_true, -y_score)

    # FPR at 95% TPR
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    idx_95 = np.argmax(tpr >= 0.95)
    fpr95 = float(fpr[idx_95]) if np.any(tpr >= 0.95) else float("nan")

    # Detection Error
    # 최적 임계값에서 (FPR + FNR) / 2
    detection_errors = 0.5 * (fpr + (1 - tpr))
    min_detection_error = float(np.min(detection_errors))

    return {
        "auroc": float(auroc),
        "aupr_out": float(aupr_out),
        "aupr_in": float(aupr_in),
        "fpr95": fpr95,
        "detection_error": min_detection_error
    }


def bootstrap_auc(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    random_seed: int = 42
) -> Tuple[float, float]:
    """
    Bootstrap을 사용한 AUROC 신뢰구간 계산

    Args:
        id_scores: ID 데이터 점수들
        ood_scores: OOD 데이터 점수들
        n_bootstrap: Bootstrap 반복 횟수
        confidence_level: 신뢰수준
        random_seed: 랜덤 시드

    Returns:
        (lower_bound, upper_bound): 신뢰구간
    """
    rng = np.random.default_rng(random_seed)

    # 전체 데이터
    y_true = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    y_score = np.concatenate([id_scores, ood_scores])
    n_samples = len(y_true)

    aurocs = []

    for _ in range(n_bootstrap):
        # Bootstrap 샘플링
        indices = rng.choice(n_samples, size=n_samples, replace=True)
        y_true_boot = y_true[indices]
        y_score_boot = y_score[indices]

        # AUROC 계산
        auroc_boot = roc_auc_score(y_true_boot, y_score_boot)
        aurocs.append(auroc_boot)

    aurocs = np.array(aurocs)

    # 신뢰구간 계산
    alpha = 1 - confidence_level
    lower_percentile = 100 * (alpha / 2)
    upper_percentile = 100 * (1 - alpha / 2)

    lower_bound = float(np.percentile(aurocs, lower_percentile))
    upper_bound = float(np.percentile(aurocs, upper_percentile))

    return lower_bound, upper_bound


def plot_score_distribution(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    save_path: str,
    title: str = "Score Distribution",
    bins: int = 50,
    alpha: float = 0.7,
    figsize: Tuple[int, int] = (10, 6)
) -> str:
    """
    ID vs OOD 점수 분포 히스토그램 생성

    Args:
        id_scores: ID 데이터 점수들
        ood_scores: OOD 데이터 점수들
        save_path: 저장 경로
        title: 그래프 제목
        bins: 히스토그램 bins 수
        alpha: 투명도
        figsize: 그림 크기

    Returns:
        str: 저장된 파일 경로
    """
    try:
        plt.figure(figsize=figsize)

        # 히스토그램 그리기
        plt.hist(id_scores, bins=bins, alpha=alpha, label='ID (In-Distribution)',
                color='blue', density=True, edgecolor='black', linewidth=0.5)
        plt.hist(ood_scores, bins=bins, alpha=alpha, label='OOD (Out-of-Distribution)',
                color='red', density=True, edgecolor='black', linewidth=0.5)

        # 통계선 추가
        plt.axvline(id_scores.mean(), color='blue', linestyle='--', alpha=0.8,
                   label=f'ID 평균: {id_scores.mean():.3f}')
        plt.axvline(ood_scores.mean(), color='red', linestyle='--', alpha=0.8,
                   label=f'OOD 평균: {ood_scores.mean():.3f}')

        # 메트릭 계산 및 표시
        metrics = compute_ood_metrics(id_scores, ood_scores)
        auroc = metrics['auroc']

        plt.xlabel('OOD Score')
        plt.ylabel('Density')
        plt.title(f'{title}\nAUROC: {auroc:.3f}')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # 저장
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        return save_path

    except Exception as e:
        print(f"[WARNING] 히스토그램 생성 실패: {e}")
        return None


def plot_roc_curve(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    save_path: str,
    title: str = "ROC Curve",
    figsize: Tuple[int, int] = (8, 6)
) -> str:
    """
    ROC 곡선 그리기

    Args:
        id_scores: ID 데이터 점수들
        ood_scores: OOD 데이터 점수들
        save_path: 저장 경로
        title: 그래프 제목
        figsize: 그림 크기

    Returns:
        str: 저장된 파일 경로
    """
    try:
        # 레이블 및 점수 준비
        y_true = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
        y_score = np.concatenate([id_scores, ood_scores])

        # ROC 곡선 계산
        fpr, tpr, _ = roc_curve(y_true, y_score)
        auroc = roc_auc_score(y_true, y_score)

        # 그래프 그리기
        plt.figure(figsize=figsize)
        plt.plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUROC = {auroc:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Classifier')

        # FPR@95% TPR 표시
        idx_95 = np.argmax(tpr >= 0.95)
        if np.any(tpr >= 0.95):
            plt.plot(fpr[idx_95], 0.95, 'ro', markersize=8,
                    label=f'FPR@95%TPR = {fpr[idx_95]:.3f}')

        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)

        # 저장
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        return save_path

    except Exception as e:
        print(f"[WARNING] ROC 곡선 생성 실패: {e}")
        return None


def evaluate_multiple_methods(
    id_scores_dict: Dict[str, np.ndarray],
    ood_scores_dict: Dict[str, np.ndarray],
    save_dir: str,
    dataset_name: str = "Unknown"
) -> Dict[str, Dict[str, float]]:
    """
    여러 방법들의 성능을 종합적으로 평가

    Args:
        id_scores_dict: {method: id_scores} 딕셔너리
        ood_scores_dict: {method: ood_scores} 딕셔너리
        save_dir: 결과 저장 디렉토리
        dataset_name: 데이터셋 이름

    Returns:
        Dict: 각 방법별 메트릭 결과
    """
    os.makedirs(save_dir, exist_ok=True)

    results = {}
    method_names = list(id_scores_dict.keys())

    # 각 방법별 평가
    for method in method_names:
        print(f"\n[INFO] Evaluating {method}...")

        id_scores = id_scores_dict[method]
        ood_scores = ood_scores_dict[method]

        # 메트릭 계산
        metrics = compute_ood_metrics(id_scores, ood_scores)
        results[method] = metrics

        # Bootstrap 신뢰구간
        ci_low, ci_high = bootstrap_auc(id_scores, ood_scores)
        results[method]['auroc_ci_low'] = ci_low
        results[method]['auroc_ci_high'] = ci_high

        # 시각화
        hist_path = os.path.join(save_dir, f"{method}_{dataset_name}_histogram.png")
        roc_path = os.path.join(save_dir, f"{method}_{dataset_name}_roc.png")

        plot_score_distribution(id_scores, ood_scores, hist_path,
                              title=f"{method} - {dataset_name}")
        plot_roc_curve(id_scores, ood_scores, roc_path,
                      title=f"{method} ROC - {dataset_name}")

        print(f"  AUROC: {metrics['auroc']:.3f} [{ci_low:.3f}, {ci_high:.3f}]")
        print(f"  FPR95: {metrics['fpr95']:.3f}")
        print(f"  AUPR-Out: {metrics['aupr_out']:.3f}")

    # 비교 표 생성
    comparison_table_path = os.path.join(save_dir, f"{dataset_name}_comparison.txt")
    create_comparison_table(results, comparison_table_path)

    return results


def create_comparison_table(
    results: Dict[str, Dict[str, float]],
    save_path: str
):
    """
    성능 비교 표 생성

    Args:
        results: 평가 결과 딕셔너리
        save_path: 저장 경로
    """
    with open(save_path, 'w') as f:
        f.write("Method Comparison Results\n")
        f.write("=" * 80 + "\n\n")

        # 헤더
        f.write(f"{'Method':<15} {'AUROC':<8} {'CI-Low':<8} {'CI-High':<8} {'FPR95':<8} {'AUPR-Out':<8}\n")
        f.write("-" * 80 + "\n")

        # 각 방법별 결과
        for method, metrics in results.items():
            f.write(f"{method:<15} ")
            f.write(f"{metrics['auroc']:<8.3f} ")
            f.write(f"{metrics.get('auroc_ci_low', 0):<8.3f} ")
            f.write(f"{metrics.get('auroc_ci_high', 0):<8.3f} ")
            f.write(f"{metrics['fpr95']:<8.3f} ")
            f.write(f"{metrics['aupr_out']:<8.3f}\n")

        f.write("\n")

        # 최고 성능 표시
        best_auroc_method = max(results.keys(), key=lambda x: results[x]['auroc'])
        best_fpr95_method = min(results.keys(), key=lambda x: results[x]['fpr95'])

        f.write("Best Performance:\n")
        f.write(f"  Highest AUROC: {best_auroc_method} ({results[best_auroc_method]['auroc']:.3f})\n")
        f.write(f"  Lowest FPR95:  {best_fpr95_method} ({results[best_fpr95_method]['fpr95']:.3f})\n")

    print(f"[INFO] 비교 표 저장: {save_path}")


def calibrate_threshold(
    id_scores: np.ndarray,
    target_fpr: float = 0.05
) -> float:
    """
    목표 FPR에 맞는 임계값 계산

    Args:
        id_scores: ID 데이터 점수들
        target_fpr: 목표 False Positive Rate

    Returns:
        float: 임계값
    """
    return float(np.quantile(id_scores, 1.0 - target_fpr))