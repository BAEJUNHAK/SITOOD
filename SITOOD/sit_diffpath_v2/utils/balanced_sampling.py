"""
클래스별 균등 샘플링 유틸리티 (sit_diffpath에서 복사)
ImageNet 같은 클래스별 폴더 구조에서 균등하게 샘플링
"""

import os
import random
from collections import defaultdict
from typing import List, Dict, Optional
import numpy as np


def detect_class_structure(image_paths: List[str]) -> Dict[str, List[str]]:
    """
    이미지 경로들에서 클래스 구조 탐지

    Args:
        image_paths: 이미지 파일 경로들

    Returns:
        Dict[class_name, List[image_paths]]: 클래스별 이미지 경로들
    """
    class_to_paths = defaultdict(list)

    for path in image_paths:
        # 디렉토리 이름을 클래스로 사용
        class_name = os.path.basename(os.path.dirname(path))
        class_to_paths[class_name].append(path)

    return dict(class_to_paths)


def analyze_class_distribution(image_paths: List[str]) -> Dict[str, any]:
    """
    클래스 분포 분석

    Args:
        image_paths: 이미지 파일 경로들

    Returns:
        Dict: 분석 결과
    """
    class_to_paths = detect_class_structure(image_paths)

    if len(class_to_paths) == 0:
        return {
            'total_samples': 0,
            'n_classes': 0,
            'min_samples_per_class': 0,
            'max_samples_per_class': 0,
            'mean_samples_per_class': 0,
            'class_balance_ratio': 0.0,
            'balance_status': 'empty'
        }

    class_counts = [len(paths) for paths in class_to_paths.values()]
    min_count = min(class_counts)
    max_count = max(class_counts)
    mean_count = np.mean(class_counts)

    # 균형 상태 판단
    if min_count == max_count:
        balance_status = "perfect"
    elif min_count / max_count >= 0.8:
        balance_status = "good"
    elif min_count / max_count >= 0.5:
        balance_status = "moderate"
    else:
        balance_status = "poor"

    return {
        'total_samples': len(image_paths),
        'n_classes': len(class_to_paths),
        'min_samples_per_class': min_count,
        'max_samples_per_class': max_count,
        'mean_samples_per_class': mean_count,
        'class_balance_ratio': min_count / max_count,
        'balance_status': balance_status,
        'class_counts': {cls: len(paths) for cls, paths in class_to_paths.items()}
    }


def balanced_sampling_by_class(
    image_paths: List[str],
    max_samples: int,
    sampling_strategy: str = "proportional",
    min_samples_per_class: int = 1,
    random_seed: int = 42
) -> List[str]:
    """
    클래스별 균등 샘플링

    Args:
        image_paths: 전체 이미지 경로들
        max_samples: 최대 샘플 수
        sampling_strategy: "proportional", "equal", "weighted"
        min_samples_per_class: 클래스당 최소 샘플 수
        random_seed: 랜덤 시드

    Returns:
        List[str]: 균등 샘플링된 이미지 경로들
    """
    if len(image_paths) <= max_samples:
        return image_paths

    # 랜덤 시드 설정
    random.seed(random_seed)
    np.random.seed(random_seed)

    # 클래스별 그룹화
    class_to_paths = detect_class_structure(image_paths)

    if len(class_to_paths) == 1:
        # 클래스가 하나뿐이면 단순 랜덤 샘플링
        return random.sample(image_paths, max_samples)

    print(f"[INFO] 감지된 클래스 수: {len(class_to_paths)}")
    print(f"[INFO] 클래스별 샘플 수: {[(cls, len(paths)) for cls, paths in list(class_to_paths.items())[:5]]}")

    if sampling_strategy == "equal":
        # 각 클래스에서 동일한 수 샘플링
        samples_per_class = max(min_samples_per_class, max_samples // len(class_to_paths))

    elif sampling_strategy == "proportional":
        # 원래 비율 유지하면서 샘플링
        total_samples = len(image_paths)

    elif sampling_strategy == "weighted":
        # 클래스 수에 따라 가중치 부여 (적은 클래스에 더 많은 기회)
        class_weights = {cls: 1.0 / len(paths) for cls, paths in class_to_paths.items()}
        total_weight = sum(class_weights.values())
        class_weights = {cls: w / total_weight for cls, w in class_weights.items()}

    sampled_paths = []

    if sampling_strategy == "equal":
        # 균등 샘플링
        for class_name, paths in class_to_paths.items():
            n_samples = min(samples_per_class, len(paths))
            sampled = random.sample(paths, n_samples)
            sampled_paths.extend(sampled)

        # 부족한 만큼 추가 샘플링
        remaining = max_samples - len(sampled_paths)
        if remaining > 0:
            remaining_paths = []
            for class_name, paths in class_to_paths.items():
                remaining_paths.extend([p for p in paths if p not in sampled_paths])

            if remaining_paths:
                additional = random.sample(remaining_paths, min(remaining, len(remaining_paths)))
                sampled_paths.extend(additional)

    elif sampling_strategy == "proportional":
        # 비례 샘플링
        for class_name, paths in class_to_paths.items():
            class_ratio = len(paths) / total_samples
            target_samples = max(min_samples_per_class, int(max_samples * class_ratio))
            target_samples = min(target_samples, len(paths))

            sampled = random.sample(paths, target_samples)
            sampled_paths.extend(sampled)

        # 목표 수에 맞춰 조정
        if len(sampled_paths) > max_samples:
            sampled_paths = random.sample(sampled_paths, max_samples)
        elif len(sampled_paths) < max_samples:
            remaining_paths = [p for p in image_paths if p not in sampled_paths]
            if remaining_paths:
                additional_needed = max_samples - len(sampled_paths)
                additional = random.sample(remaining_paths, min(additional_needed, len(remaining_paths)))
                sampled_paths.extend(additional)

    elif sampling_strategy == "weighted":
        # 가중치 기반 샘플링
        for class_name, paths in class_to_paths.items():
            weight = class_weights[class_name]
            target_samples = max(min_samples_per_class, int(max_samples * weight))
            target_samples = min(target_samples, len(paths))

            sampled = random.sample(paths, target_samples)
            sampled_paths.extend(sampled)

    # 최종 조정
    if len(sampled_paths) > max_samples:
        sampled_paths = random.sample(sampled_paths, max_samples)

    # 결과 통계
    final_class_counts = defaultdict(int)
    for path in sampled_paths:
        class_name = os.path.basename(os.path.dirname(path))
        final_class_counts[class_name] += 1

    print(f"[INFO] 샘플링 전략: {sampling_strategy}")
    print(f"[INFO] 최종 샘플 수: {len(sampled_paths)}")
    print(f"[INFO] 클래스별 최종 분포: {dict(list(final_class_counts.items())[:5])}")

    return sampled_paths


def smart_sampling(
    image_paths: List[str],
    max_samples: int,
    sampling_strategy: str = "auto",
    random_seed: int = 42
) -> List[str]:
    """
    스마트 샘플링 (클래스 구조 자동 탐지 및 적절한 전략 선택)

    Args:
        image_paths: 이미지 파일 경로들
        max_samples: 최대 샘플 수
        sampling_strategy: "auto", "equal", "proportional", "weighted", "random"
        random_seed: 랜덤 시드

    Returns:
        List[str]: 샘플링된 이미지 경로들
    """
    if len(image_paths) <= max_samples:
        return image_paths

    # 클래스 분포 분석
    analysis = analyze_class_distribution(image_paths)

    # 자동 전략 선택
    if sampling_strategy == "auto":
        if analysis['n_classes'] <= 1:
            sampling_strategy = "random"
        elif analysis['balance_status'] in ["perfect", "good"]:
            sampling_strategy = "proportional"
        elif analysis['n_classes'] > 100:  # 많은 클래스
            sampling_strategy = "proportional"
        else:
            sampling_strategy = "equal"

        print(f"[INFO] 자동 선택된 샘플링 전략: {sampling_strategy}")
        print(f"[INFO] 근거: {analysis['n_classes']} 클래스, 균형상태: {analysis['balance_status']}")

    # 전략에 따른 샘플링
    if sampling_strategy == "random":
        # 단순 랜덤 샘플링
        random.seed(random_seed)
        return random.sample(image_paths, max_samples)

    elif sampling_strategy in ["equal", "proportional", "weighted"]:
        # 클래스별 균등 샘플링
        return balanced_sampling_by_class(
            image_paths=image_paths,
            max_samples=max_samples,
            sampling_strategy=sampling_strategy,
            random_seed=random_seed
        )

    else:
        raise ValueError(f"Unknown sampling strategy: {sampling_strategy}")


# 추가 유틸리티 함수들
def get_class_distribution_summary(image_paths: List[str]) -> str:
    """클래스 분포 요약 문자열 반환"""
    analysis = analyze_class_distribution(image_paths)

    summary = f"Classes: {analysis['n_classes']}, "
    summary += f"Samples: {analysis['total_samples']}, "
    summary += f"Balance: {analysis['balance_status']} "
    summary += f"(ratio: {analysis['class_balance_ratio']:.3f})"

    return summary


def validate_sampling_result(original_paths: List[str], sampled_paths: List[str]) -> Dict[str, any]:
    """샘플링 결과 검증"""
    original_analysis = analyze_class_distribution(original_paths)
    sampled_analysis = analyze_class_distribution(sampled_paths)

    # 클래스 커버리지 계산
    original_classes = set(original_analysis['class_counts'].keys())
    sampled_classes = set(sampled_analysis['class_counts'].keys())
    class_coverage = len(sampled_classes) / len(original_classes) if original_classes else 1.0

    return {
        'original_summary': get_class_distribution_summary(original_paths),
        'sampled_summary': get_class_distribution_summary(sampled_paths),
        'class_coverage': class_coverage,
        'sampling_ratio': len(sampled_paths) / len(original_paths),
        'balance_improvement': sampled_analysis['class_balance_ratio'] >= original_analysis['class_balance_ratio']
    }